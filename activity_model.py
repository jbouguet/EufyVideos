#!/usr/bin/env python3
"""
Sequence model scoring how *reliable* a multi-camera episode is, i.e. how
likely it reflects one subject physically moving between fields of view
rather than unrelated triggers that happened to coincide.

Idea (no labels needed)
-----------------------
Real trigger history = physical movement + coincidences. Build *surrogate*
histories where each camera's entire timeline is shifted by its own random
offset (5-60 min). Surrogates keep each camera's rhythm, streaks, and the
"household is busy this hour" effect, but destroy second-level cross-camera
timing, so every multi-camera episode in a surrogate is a coincidence.

Fit the same first-order Markov model to real and to surrogate episodes:

    P(episode) = P(first camera) * prod P(next camera, lag bin | camera) * P(END | last camera)

For an episode e, the density ratio

    r(e) = N_real * P_real(e) / (N_surrogate_per_copy * P_surrogate(e))

is the number of real episodes like e per chance one, so

    reliability(e) = max(0, 1 - 1/r(e))

estimates the fraction of episodes like e that are genuine movement. Each
transition's own log-ratio shows which link is solid and which is noise
(`weakest_link`). Single-camera episodes are not scored (NaN): sequence
structure says nothing about them; use false-positive streak flags instead.

Activity types get a direct, model-free estimate as well:
    type reliability = 1 - (matches per surrogate) / (matches in real data)
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

import camera_topology as topo
from activity_analysis import assign_episodes
from logging_config import create_logger

logger = create_logger(__name__)

# Lag between consecutive first triggers within an episode (seconds)
LAG_EDGES = np.array([3, 8, 15, 30, 60, 120])
LAG_LABELS = ["0-3s", "3-8s", "8-15s", "15-30s", "30-60s", "60-120s", ">120s"]


def episode_firsts(df: pd.DataFrame, gap_s: float = 20.0) -> Tuple[pd.DataFrame, pd.Series]:
    """
    First trigger of each camera in each episode, with the previous camera and
    lag bin. Returns (firsts, per-event episode id aligned with df.index).
    """
    d = df[["device", "start_s", "end_s"]].sort_values("start_s", kind="stable")
    ep = assign_episodes(d["start_s"].to_numpy(), d["end_s"].to_numpy(), gap_s)
    d = d.assign(episode=ep)
    f = d.drop_duplicates(["episode", "device"]).copy()
    grp = f.groupby("episode", sort=False)
    f["prev"] = grp["device"].shift()
    f["dt"] = f["start_s"] - grp["start_s"].shift()
    f["lag_bin"] = np.where(f["prev"].isna(), -1, np.searchsorted(LAG_EDGES, f["dt"].fillna(0), side="right"))
    f["is_first"] = f["prev"].isna()
    f["is_last"] = ~f["episode"].duplicated(keep="last")
    f["n_cameras"] = f.groupby("episode")["device"].transform("size")
    return f, pd.Series(ep, index=d.index, name="episode").reindex(df.index)


@dataclass
class _Counts:
    start: pd.Series
    trans: pd.Series  # index (prev, device, lag_bin)
    end: pd.Series
    n_episodes: float

    @classmethod
    def from_firsts(cls, f: pd.DataFrame, scale: float = 1.0) -> "_Counts":
        t = f[~f.is_first]
        return cls(
            start=f.loc[f.is_first, "device"].value_counts() / scale,
            trans=t.groupby(["prev", "device", "lag_bin"]).size() / scale,
            end=f.loc[f.is_last, "device"].value_counts() / scale,
            n_episodes=f["episode"].nunique() / scale,
        )


@dataclass
class ActivitySequenceModel:
    gap_s: float = 20.0
    n_surrogates: int = 8
    min_shift_s: float = 300.0
    max_shift_s: float = 3600.0
    alpha: float = 0.5  # Dirichlet smoothing
    seed: int = 0

    cameras: List[str] = field(default_factory=list)
    real: Optional[_Counts] = None
    surr: Optional[_Counts] = None
    type_reliability: Optional[pd.DataFrame] = None
    sequence_reliability: Optional[pd.DataFrame] = None

    # ------------------------------------------------------------------ fit
    def surrogate(self, df: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
        shifts = {
            c: rng.choice([-1, 1]) * rng.uniform(self.min_shift_s, self.max_shift_s) for c in df["device"].unique()
        }
        off = df["device"].map(shifts).to_numpy()
        return df.assign(start_s=df["start_s"].to_numpy() + off, end_s=df["end_s"].to_numpy() + off)

    def fit(self, df: pd.DataFrame) -> "ActivitySequenceModel":
        """Fit on cleaned events (likely false positives already removed)."""
        rng = np.random.default_rng(self.seed)
        self.cameras = sorted(df["device"].unique())
        f_real, _ = episode_firsts(df, self.gap_s)
        surr_firsts = []
        for k in range(self.n_surrogates):
            fk, _ = episode_firsts(self.surrogate(df, rng), self.gap_s)
            fk["episode"] = fk["episode"] + (k + 1) * 10_000_000
            surr_firsts.append(fk)
        f_surr = pd.concat(surr_firsts)
        self.real = _Counts.from_firsts(f_real)
        self.surr = _Counts.from_firsts(f_surr, scale=self.n_surrogates)
        self._build_log_ratios()
        self.type_reliability = self._empirical_reliability(f_real, f_surr, by="type")
        self.sequence_reliability = self._empirical_reliability(f_real, f_surr, by="sequence")
        logger.info(
            f"Activity model: {self.real.n_episodes:,.0f} real episodes vs "
            f"{self.surr.n_episodes:,.0f} per surrogate ({self.n_surrogates} surrogates)"
        )
        return self

    def _probs(self, c: _Counts) -> Tuple[pd.Series, pd.Series, pd.Series]:
        a, C, B = self.alpha, len(self.cameras), len(LAG_LABELS)
        start = (c.start.reindex(self.cameras, fill_value=0) + a) / (c.n_episodes + a * C)
        out = c.trans.groupby(level=0).sum().reindex(self.cameras, fill_value=0) + c.end.reindex(
            self.cameras, fill_value=0
        )
        denom = out + a * (C * B + 1)
        idx = pd.MultiIndex.from_product([self.cameras, self.cameras, range(B)], names=["prev", "device", "lag_bin"])
        trans = (c.trans.reindex(idx, fill_value=0) + a) / denom.reindex(idx.get_level_values(0)).to_numpy()
        end = (c.end.reindex(self.cameras, fill_value=0) + a) / denom
        return start, trans, end

    def _build_log_ratios(self) -> None:
        rs, rt, re_ = self._probs(self.real)
        ss, st, se = self._probs(self.surr)
        self.lr_start = np.log(rs / ss)
        self.lr_trans = np.log(rt / st)
        self.lr_end = np.log(re_ / se)
        self.lr_const = np.log(self.real.n_episodes / self.surr.n_episodes)

    def _empirical_reliability(self, f_real: pd.DataFrame, f_surr: pd.DataFrame, by: str) -> pd.DataFrame:
        def seqs(f):
            return f.groupby("episode", sort=False)["device"].agg(tuple)

        real_s, surr_s = seqs(f_real), seqs(f_surr)
        if by == "sequence":
            rc = real_s[real_s.map(len) >= 2].value_counts()
            sc = surr_s[surr_s.map(len) >= 2].value_counts() / self.n_surrogates
            out = pd.DataFrame({"real": rc, "chance": sc.reindex(rc.index, fill_value=0)})
            out.index = [" → ".join(s) for s in out.index]
            out.index.name = "sequence"
        else:
            rc_seq, sc_seq = real_s.value_counts(), surr_s.value_counts() / self.n_surrogates
            rows = []
            for name, at in topo.ACTIVITY_TYPES.items():
                r = sum(n for s, n in rc_seq.items() if at.matches(list(s)))
                c = sum(n for s, n in sc_seq.items() if at.matches(list(s)))
                rows.append(dict(activity=name, real=r, chance=c))
            out = pd.DataFrame(rows).set_index("activity")
        out["reliability"] = (1 - out["chance"] / out["real"]).clip(lower=0)
        return out.sort_values("real", ascending=False).reset_index()

    # ---------------------------------------------------------------- score
    def score(self, df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series]:
        """
        Score every episode of `df` (cleaned events). Returns (per-episode
        scores, per-event episode id aligned with df.index). Episode ids match
        activity_analysis.build_episodes on the same df and gap.
        """
        f, ep = episode_firsts(df, self.gap_s)
        cam_ok = f["device"].isin(self.cameras) & (f["prev"].isna() | f["prev"].isin(self.cameras))
        lr = np.zeros(len(f))
        first = f["is_first"].to_numpy()
        lr[first] = self.lr_start.reindex(f.loc[first, "device"]).to_numpy()
        tidx = pd.MultiIndex.from_arrays([f.loc[~first, "prev"], f.loc[~first, "device"], f.loc[~first, "lag_bin"]])
        lr[~first] = self.lr_trans.reindex(tidx).to_numpy()
        last = f["is_last"].to_numpy()
        lr_end = np.zeros(len(f))
        lr_end[last] = self.lr_end.reindex(f.loc[last, "device"]).to_numpy()
        f = f.assign(lr=np.where(cam_ok, lr, 0.0), lr_end=np.where(cam_ok, lr_end, 0.0))

        g = f.groupby("episode", sort=True)
        out = pd.DataFrame({"log_ratio": g["lr"].sum() + g["lr_end"].sum() + self.lr_const, "n_cameras": g.size()})
        out["reliability"] = (1 - np.exp(-out["log_ratio"])).clip(lower=0)
        out.loc[out.n_cameras < 2, ["log_ratio", "reliability"]] = np.nan

        t = f[~f.is_first]
        if len(t):
            w = t.loc[t.groupby("episode")["lr"].idxmin()]
            link = w["prev"] + " → " + w["device"] + " (" + w["lag_bin"].map(lambda b: LAG_LABELS[b]) + ")"
            out["weakest_link"] = pd.Series(link.to_numpy(), index=w["episode"].to_numpy())
            out["weakest_link_lr"] = pd.Series(w["lr"].to_numpy(), index=w["episode"].to_numpy())
        return out.drop(columns="n_cameras").reset_index(), ep

    # -------------------------------------------------------------- reports
    def transition_table(self, min_real: float = 20) -> pd.DataFrame:
        """Per (A → B, lag bin): real vs chance counts and reliability."""
        idx = self.real.trans.index.union(self.surr.trans.index)
        t = pd.DataFrame(
            {"real": self.real.trans.reindex(idx, fill_value=0), "chance": self.surr.trans.reindex(idx, fill_value=0)}
        ).reset_index()
        t = t[t.real >= min_real]
        t["lag"] = t["lag_bin"].map(lambda b: LAG_LABELS[b])
        t["reliability"] = (1 - t["chance"] / t["real"]).clip(lower=0)
        lookup = topo.edge_lookup()
        t["declared"] = [lookup[(a, b)].kind if (a, b) in lookup else "" for a, b in zip(t.prev, t.device)]
        return t.rename(columns={"prev": "a", "device": "b"})[
            ["a", "b", "lag", "declared", "real", "chance", "reliability"]
        ].sort_values("real", ascending=False)
