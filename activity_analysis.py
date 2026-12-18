#!/usr/bin/env python3
"""
Cross-camera activity analysis over the full trigger history (videos.csv).

Works purely from trigger metadata (start time, duration, device) -- no video
decoding -- so it runs over years of data in seconds.

Pipeline
--------
1. load_events          Clean the event table (clip corrupt durations).
2. detect_streaks       Same-camera runs of back-to-back triggers, scored for
                        "false positive" likelihood (low corroboration by
                        neighbor cameras, machine-regular retriggering, night).
3. pair_coupling        For every camera pair, how much more often they fire
                        within +/-W seconds of each other than chance (null =
                        same events shifted by whole days, which preserves the
                        daily rhythm). Gives an empirical graph to compare
                        with camera_topology.EDGES.
4. coupling_over_time   Monthly lift per pair -> detects camera re-aims,
                        outages, and hardware swaps.
5. build_episodes       Chains events across cameras into episodes (bursts of
                        activity), with first-appearance camera order.
6. transitions/motifs   Directed camera-to-camera transitions and frequent
                        multi-camera sequences, labeled with activity types.
7. write_report         HTML report + CSVs.

Usage:
    python activity_analysis.py [--videos PATH] [--out DIR]
"""

import argparse
import os
from collections import Counter, defaultdict
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

import camera_topology as topo
from logging_config import create_logger

logger = create_logger(__name__)

DEFAULT_VIDEOS = "/Users/GZ5MCM/Documents/EufySecurityVideos/stories/videos.csv"

# Durations above this are metadata glitches (seen on Front Entrance: 15 h clips).
MAX_VALID_DURATION_S = 600.0
DAY_S = 86400.0


# --------------------------------------------------------------------------- #
# 1. Loading
# --------------------------------------------------------------------------- #
def load_events(path: str) -> pd.DataFrame:
    """Load videos.csv into a cleaned event table (see prepare_events)."""
    df = pd.read_csv(path, encoding="utf-8-sig", usecols=["Date Time", "Duration", "Device", "Serial", "Filename"])
    df["t"] = pd.to_datetime(df["Date Time"])
    df = df.drop(columns=["Date Time"]).rename(columns={"Device": "device", "Serial": "serial", "Filename": "filename"})
    return prepare_events(df)


def prepare_events(df: pd.DataFrame) -> pd.DataFrame:
    """
    Normalize a raw event table with columns t (datetime), device, Duration
    (seconds) [, filename, serial]: clip corrupt durations, add start_s/end_s
    (epoch seconds), day, hour; sort by start.
    """
    df = df.copy()
    df["duration_suspect"] = df["Duration"] > MAX_VALID_DURATION_S
    df["dur"] = df["Duration"].clip(upper=MAX_VALID_DURATION_S)
    df["start_s"] = (df["t"] - pd.Timestamp(0)).dt.total_seconds()
    df["end_s"] = df["start_s"] + df["dur"]
    df["day"] = df["t"].dt.normalize()
    df["hour"] = df["t"].dt.hour
    df = df.sort_values("start_s", kind="stable").reset_index(drop=True)
    unknown = set(df.device) - set(topo.CAMERAS)
    if unknown:
        logger.warning(f"Devices not in camera_topology: {sorted(unknown)}")
    logger.info(
        f"Loaded {len(df):,} events, {df.t.min()} -> {df.t.max()}, "
        f"{df.duration_suspect.sum()} suspect durations clipped"
    )
    return df


def detect_false_positives(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series, Dict[str, List[str]]]:
    """
    Two-pass false-positive detection. Pass 1 measures empirical coupling on
    all events to find each camera's informative neighbors; pass 2 scores
    same-camera streaks against them. Returns (streaks, per-event likely_fp
    boolean Series aligned with df.index, informative neighbors).
    """
    informative = informative_neighbors(symmetric_coupling(pair_coupling(df)))
    logger.debug("Informative neighbors: " + "; ".join(f"{k}: {', '.join(v)}" for k, v in sorted(informative.items())))
    streaks, sid = detect_streaks(df, informative=informative)
    fp_ids = set(streaks.loc[streaks.verdict == "likely false positive", "streak_id"]) if len(streaks) else set()
    likely_fp = sid.isin(fp_ids)
    logger.info(f"{len(streaks)} streaks, {likely_fp.sum():,} events flagged as likely false positives")
    return streaks, likely_fp, informative


def device_times(df: pd.DataFrame) -> Dict[str, np.ndarray]:
    return {d: g["start_s"].to_numpy() for d, g in df.groupby("device")}


# --------------------------------------------------------------------------- #
# 2. Same-camera streaks / false positives
# --------------------------------------------------------------------------- #
def _corroborated(starts: np.ndarray, ends: np.ndarray, other: np.ndarray, pad: float) -> np.ndarray:
    """For each [start, end] interval, is there an `other` start in [start-pad, end+pad]?"""
    if len(other) == 0:
        return np.zeros(len(starts), dtype=bool)
    idx = np.searchsorted(other, starts - pad)
    ok = idx < len(other)
    hit = np.zeros(len(starts), dtype=bool)
    hit[ok] = other[idx[ok]] <= ends[ok] + pad
    return hit


def detect_streaks(
    df: pd.DataFrame,
    gap_s: float = 300.0,
    min_events: int = 30,
    corroboration_pad_s: float = 60.0,
    informative: Optional[Dict[str, List[str]]] = None,
) -> Tuple[pd.DataFrame, pd.Series]:
    """
    Group same-camera events whose start is within `gap_s` of the previous
    event's end. Streaks with >= `min_events` events are scored.

    `informative` maps each camera to the neighbors whose firing actually
    corroborates it (empirically coupled cameras, see informative_neighbors).
    Defaults to all declared edges.

    Returns (streaks DataFrame, per-event streak id Series aligned with df).
    """
    d = df.sort_values(["device", "start_s"])
    prev_end = d.groupby("device")["end_s"].shift()
    new = (d["start_s"] - prev_end > gap_s) | prev_end.isna()
    sid = new.cumsum()
    sid.name = "streak_id"

    times = device_times(df)
    day_sets = {dev: set(g["day"]) for dev, g in df.groupby("device")}

    rows = []
    for s, g in d.groupby(sid):
        if len(g) < min_events:
            continue
        dev = g["device"].iat[0]
        starts, ends = g["start_s"].to_numpy(), g["end_s"].to_numpy()
        if informative is not None:
            nbrs = informative.get(dev, [])
        else:
            nbrs = topo.neighbors(dev, ("overlap", "adjacent", "external"))
        days = set(g["day"])
        active_nbrs = [n for n in nbrs if n in times and day_sets[n] & days]
        if active_nbrs:
            hit = np.zeros(len(g), dtype=bool)
            for n in active_nbrs:
                hit |= _corroborated(starts, ends, times[n], corroboration_pad_s)
            corr = hit.mean()
            # Entry/exit corroboration: a person who walks in, stays, and leaves
            # is corroborated at the ends of the streak even if not in the middle.
            ends_hit = bool(hit[:3].any() or hit[-3:].any())
        else:
            corr = np.nan
            ends_hit = False
        iv = np.diff(starts)
        span = ends.max() - starts.min()
        hours = g["hour"].to_numpy()
        rows.append(
            dict(
                streak_id=s,
                device=dev,
                start=g["t"].iat[0],
                end=pd.to_datetime(ends.max(), unit="s"),
                n_events=len(g),
                span_h=span / 3600,
                duty_cycle=g["dur"].sum() / span if span > 0 else 1.0,
                median_interval_s=float(np.median(iv)),
                interval_cv=float(iv.std() / iv.mean()) if iv.mean() > 0 else 0.0,
                median_dur_s=float(g["dur"].median()),
                night_frac=float(((hours >= 19) | (hours < 7)).mean()),
                corroboration=corr,
                entry_exit_corroborated=ends_hit,
                active_neighbors=", ".join(active_nbrs),
            )
        )
    st = pd.DataFrame(rows)
    if st.empty:
        return st, sid.reindex(df.index)

    def classify(r):
        c = r.corroboration
        if np.isnan(c):
            return "isolated (no informative neighbor)"
        if c < 0.10 or (c < 0.20 and r.night_frac >= 0.6):
            if r.entry_exit_corroborated and r.night_frac < 0.5:
                return "possible dwell (person stayed in view)"
            return "likely false positive"
        if c >= 0.30:
            return "likely real activity"
        return "uncertain"

    st["verdict"] = st.apply(classify, axis=1)
    # 0..1 score: higher = more FP-like
    st["fp_score"] = (
        0.6 * (1 - st["corroboration"].fillna(0.5))
        + 0.25 * st["night_frac"]
        + 0.15 * (1 - st["interval_cv"].clip(upper=2) / 2)
    ).round(3)
    st = st.sort_values("start").reset_index(drop=True)
    return st, sid.reindex(df.index)


def merge_fp_periods(streaks: pd.DataFrame, max_gap_h: float = 2.0) -> pd.DataFrame:
    """Merge FP streaks on the same camera separated by < max_gap_h (multi-day runs)."""
    fp = streaks[streaks.verdict == "likely false positive"].sort_values(["device", "start"])
    out = []
    for dev, g in fp.groupby("device"):
        cur = None
        for r in g.itertuples():
            if cur is not None and (r.start - cur["end"]).total_seconds() <= max_gap_h * 3600:
                cur["end"] = max(cur["end"], r.end)
                cur["n_events"] += r.n_events
                cur["n_streaks"] += 1
            else:
                if cur:
                    out.append(cur)
                cur = dict(device=dev, start=r.start, end=r.end, n_events=r.n_events, n_streaks=1)
        if cur:
            out.append(cur)
    p = pd.DataFrame(out)
    if not p.empty:
        p["span_h"] = (p.end - p.start).dt.total_seconds() / 3600
        p = p.sort_values("n_events", ascending=False).reset_index(drop=True)
    return p


# --------------------------------------------------------------------------- #
# 3. Pairwise coupling (empirical graph)
# --------------------------------------------------------------------------- #
SHIFTS_DAYS = [k for k in range(-7, 8) if k != 0]


def _nearest_lag(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Signed lag (b - a) to the nearest b for each a."""
    idx = np.searchsorted(b, a)
    lo = np.clip(idx - 1, 0, len(b) - 1)
    hi = np.clip(idx, 0, len(b) - 1)
    dlo, dhi = b[lo] - a, b[hi] - a
    return np.where(np.abs(dlo) <= np.abs(dhi), dlo, dhi)


def _pair_stats(a: np.ndarray, a_day: np.ndarray, b: np.ndarray, window_s: float):
    """Observed P(B within +/-W | A) and day-shift null, restricted to days B was active."""
    b_days = np.unique(np.floor(b / DAY_S))
    mask = np.isin(a_day, b_days)
    if mask.sum() < 20:
        return None
    lag = _nearest_lag(a[mask], b)
    hit = np.abs(lag) <= window_s
    p_obs = hit.mean()
    nulls = []
    for k in SHIFTS_DAYS:
        bk = b + k * DAY_S
        bk_days = b_days + k
        m = np.isin(a_day, bk_days)
        if m.sum() < 20:
            continue
        nulls.append((np.abs(_nearest_lag(a[m], bk)) <= window_s).mean())
    p_null = float(np.mean(nulls)) if nulls else np.nan
    lags = lag[hit]
    n = int(mask.sum())
    # +1 smoothing so pairs with zero chance co-occurrence get a finite lift
    lift = (hit.sum() + 1) / (p_null * n + 1) if np.isfinite(p_null) else np.nan
    return dict(
        n_a=n,
        n_hit=int(hit.sum()),
        p_obs=p_obs,
        p_null=p_null,
        lift=lift,
        median_lag_s=float(np.median(lags)) if len(lags) else np.nan,
        frac_b_after=float((lags > 0).mean()) if len(lags) else np.nan,
    )


def pair_coupling(df: pd.DataFrame, window_s: float = 60.0) -> pd.DataFrame:
    """Directed pair table: P(B fires within +/-W of A), lift over chance, lag."""
    lookup = topo.edge_lookup()
    groups = {d: g for d, g in df.groupby("device")}
    rows = []
    for a_dev, ga in groups.items():
        a = ga["start_s"].to_numpy()
        a_day = np.floor(a / DAY_S)
        for b_dev, gb in groups.items():
            if a_dev == b_dev:
                continue
            s = _pair_stats(a, a_day, gb["start_s"].to_numpy(), window_s)
            if s is None:
                continue
            e = lookup.get((a_dev, b_dev))
            rows.append(dict(a=a_dev, b=b_dev, declared=e.kind if e else "", **s))
    return pd.DataFrame(rows)


def symmetric_coupling(pairs: pd.DataFrame) -> pd.DataFrame:
    """Undirected view: geometric mean of the two directed lifts."""
    p = pairs.copy()
    p["key"] = p.apply(lambda r: tuple(sorted((r.a, r.b))), axis=1)
    g = p.groupby("key").agg(
        lift=("lift", lambda x: float(np.exp(np.log(x.clip(lower=1e-3)).mean()))),
        p_obs_max=("p_obs", "max"),
        n_hit=("n_hit", "sum"),
        declared=("declared", "first"),
    )
    g["a"] = [k[0] for k in g.index]
    g["b"] = [k[1] for k in g.index]
    return g.reset_index(drop=True).sort_values("lift", ascending=False)


def informative_neighbors(sym: pd.DataFrame, min_lift: float = 3.0, min_hits: int = 50) -> Dict[str, List[str]]:
    """Cameras whose co-firing genuinely corroborates each camera (declared or not)."""
    out: Dict[str, List[str]] = defaultdict(list)
    for r in sym[(sym.lift >= min_lift) & (sym.n_hit >= min_hits)].itertuples():
        out[r.a].append(r.b)
        out[r.b].append(r.a)
    return dict(out)


def lag_profiles(
    df: pd.DataFrame, pairs: List[Tuple[str, str]], max_lag_s: float = 60.0, bin_s: float = 4.0
) -> pd.DataFrame:
    """Histogram of signed start-to-start lag (B - A) to the nearest B event, per pair."""
    bins = np.arange(-max_lag_s, max_lag_s + bin_s, bin_s)
    rows = []
    for a_dev, b_dev in pairs:
        a = df.loc[df.device == a_dev, "start_s"].to_numpy()
        b = df.loc[df.device == b_dev, "start_s"].to_numpy()
        if len(a) == 0 or len(b) == 0:
            continue
        lag = _nearest_lag(a, b)
        h, _ = np.histogram(lag[np.abs(lag) <= max_lag_s], bins=bins)
        for c, v in zip((bins[:-1] + bins[1:]) / 2, h):
            rows.append(dict(pair=f"{a_dev} → {b_dev}", lag_s=c, count=v))
    return pd.DataFrame(rows)


def coupling_over_time(df: pd.DataFrame, pairs: List[Tuple[str, str]], window_s: float = 60.0) -> pd.DataFrame:
    """Monthly symmetric lift for selected pairs."""
    rows = []
    month = df["t"].dt.to_period("M")
    for per, g in df.groupby(month):
        dev = {d: x["start_s"].to_numpy() for d, x in g.groupby("device")}
        # null needs neighbor days; use +/- 7 day shifts within the full df
        for a_dev, b_dev in pairs:
            if a_dev not in dev or b_dev not in dev:
                continue
            full_b = df.loc[df.device == b_dev, "start_s"].to_numpy()
            a = dev[a_dev]
            s = _pair_stats(a, np.floor(a / DAY_S), full_b, window_s)
            if s is None:
                continue
            rows.append(dict(month=str(per), pair=f"{a_dev} ↔ {b_dev}", lift=s["lift"], p_obs=s["p_obs"], n=s["n_a"]))
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
# 4. Episodes, transitions, motifs
# --------------------------------------------------------------------------- #
def assign_episodes(start_s: np.ndarray, end_s: np.ndarray, gap_s: float = 20.0) -> np.ndarray:
    """
    Episode id per event (inputs sorted by start). A new episode starts when an
    event begins more than `gap_s` after every earlier event in the current
    episode has ended.
    """
    ep = np.empty(len(start_s), dtype=np.int64)
    cur, run_end = 0, -np.inf
    for i in range(len(start_s)):
        if start_s[i] > run_end + gap_s:
            cur += 1
            run_end = end_s[i]
        elif end_s[i] > run_end:
            run_end = end_s[i]
        ep[i] = cur
    return ep


def build_episodes(df: pd.DataFrame, gap_s: float = 20.0) -> Tuple[pd.DataFrame, pd.Series]:
    """
    Chain events (any camera) into episodes. Returns (episode table, per-event
    episode id aligned with df.index).

    Episode columns: episode, start, span_s, n_events, n_cameras, sequence
    (cameras by first trigger, joined with " → "), first_camera, last_camera,
    first_lags_s (each camera's first trigger relative to episode start),
    hour, activities ("; "-joined activity type names).
    """
    d = df[["device", "start_s", "end_s"]].sort_values("start_s", kind="stable")
    ep = assign_episodes(d["start_s"].to_numpy(), d["end_s"].to_numpy(), gap_s)
    d = d.assign(episode=ep)
    ep_s = pd.Series(ep, index=d.index, name="episode").reindex(df.index)

    g = d.groupby("episode", sort=True)
    eps = g.agg(start_s=("start_s", "min"), end_s=("end_s", "max"), n_events=("device", "size"))
    eps["last_camera"] = d.loc[g["end_s"].idxmax().to_numpy(), "device"].to_numpy()

    firsts = d.drop_duplicates(["episode", "device"])
    lag = firsts["start_s"] - firsts["episode"].map(eps["start_s"])
    fg = firsts.assign(lag=lag.round(0).astype(int).astype(str)).groupby("episode", sort=True)
    eps["sequence"] = fg["device"].agg(" → ".join)
    eps["first_lags_s"] = fg["lag"].agg(",".join)
    eps["n_cameras"] = fg["device"].size()
    eps["first_camera"] = fg["device"].first()

    eps["start"] = pd.to_datetime(eps["start_s"], unit="s")
    eps["span_s"] = eps["end_s"] - eps["start_s"]
    eps["hour"] = eps["start"].dt.hour
    eps["activities"] = eps["sequence"].map(_label_activities)
    eps = eps.reset_index()
    cols = [
        "episode",
        "start",
        "start_s",
        "span_s",
        "n_events",
        "n_cameras",
        "sequence",
        "first_camera",
        "last_camera",
        "first_lags_s",
        "hour",
        "activities",
    ]
    return eps[cols], ep_s


_LABEL_CACHE: Dict[str, str] = {}


def _label_activities(sequence: str) -> str:
    if sequence not in _LABEL_CACHE:
        _LABEL_CACHE[sequence] = "; ".join(topo.label_activities(sequence.split(" → ")))
    return _LABEL_CACHE[sequence]


def transitions(df: pd.DataFrame, episode: pd.Series, max_span_s: float = 600.0) -> pd.DataFrame:
    """First-appearance transitions A→B within episodes (short episodes only)."""
    d = df.assign(episode=episode).sort_values("start_s")
    span = d.groupby("episode")["end_s"].transform("max") - d.groupby("episode")["start_s"].transform("min")
    d = d[span <= max_span_s].drop_duplicates(["episode", "device"])
    nxt_dev = d.groupby("episode")["device"].shift(-1)
    nxt_t = d.groupby("episode")["start_s"].shift(-1)
    t = pd.DataFrame({"a": d["device"], "b": nxt_dev, "lag_s": nxt_t - d["start_s"]}).dropna()
    lookup = topo.edge_lookup()
    out = t.groupby(["a", "b"]).agg(n=("lag_s", "size"), median_lag_s=("lag_s", "median")).reset_index()
    out["declared"] = [lookup[(a, b)].kind if (a, b) in lookup else "" for a, b in zip(out.a, out.b)]
    tot = out.groupby("a")["n"].transform("sum")
    out["p_next"] = out["n"] / tot
    return out.sort_values("n", ascending=False)


def motifs(eps: pd.DataFrame, min_cameras: int = 2, max_span_s: float = 600.0) -> pd.DataFrame:
    m = eps[(eps.n_cameras >= min_cameras) & (eps.span_s <= max_span_s)]
    g = m.groupby("sequence").agg(
        count=("episode", "size"),
        median_span_s=("span_s", "median"),
        median_hour=("hour", "median"),
        night_frac=("hour", lambda h: ((h >= 19) | (h < 7)).mean()),
        activities=("activities", "first"),
        first_seen=("start", "min"),
        last_seen=("start", "max"),
    )
    return g.sort_values("count", ascending=False).reset_index()


# --------------------------------------------------------------------------- #
# 5. Context: availability, occupancy hints, durations
# --------------------------------------------------------------------------- #
def daily_counts(df: pd.DataFrame, col: str = "device") -> pd.DataFrame:
    return df.groupby(["day", col]).size().unstack(fill_value=0).asfreq("D", fill_value=0)


def outages(df: pd.DataFrame, min_days: int = 4) -> pd.DataFrame:
    """Runs of >= min_days with zero events for a camera that is normally busy."""
    dc = daily_counts(df)
    rows = []
    for dev in dc.columns:
        s = dc[dev]
        first, last = s[s > 0].index.min(), s[s > 0].index.max()
        s = s[first:last]
        if s.median() < 5 or topo.CAMERAS.get(dev, topo.Camera(dev, "")).indoor:
            continue  # sparse / indoor cameras are expected to be silent
        zero = s == 0
        run = (zero != zero.shift()).cumsum()
        for _, g in s[zero].groupby(run[zero]):
            if len(g) >= min_days:
                rows.append(dict(device=dev, from_day=g.index[0].date(), to_day=g.index[-1].date(), days=len(g)))
    return pd.DataFrame(rows).sort_values(["device", "from_day"]) if rows else pd.DataFrame()


def duration_context(df: pd.DataFrame, episode: pd.Series, eps: pd.DataFrame) -> pd.DataFrame:
    """Clip durations when a camera fires alone vs as part of a multi-camera episode."""
    ncam = eps.set_index("episode")["n_cameras"]
    d = df.assign(n_cam=episode.map(ncam))
    d["context"] = np.where(d["n_cam"] > 1, "multi-camera", "alone")
    return (
        d.groupby(["device", "context"])["dur"]
        .agg(n="size", median="median", p90=lambda x: x.quantile(0.9))
        .round(1)
        .unstack("context")
    )


# --------------------------------------------------------------------------- #
# 6. Report
# --------------------------------------------------------------------------- #
CAMERA_ORDER = [
    "Balcony",
    "Corner Junction",
    "Front Yard",
    "Walkway",
    "Front Door",
    "Gateway",
    "Backyard",
    "Back Alleyway",
    "Garage",
    "Back Gate",
    "Entryway",
    "Front Entrance",
    "Back Entrance",
]


def _cams(present) -> List[str]:
    return [c for c in CAMERA_ORDER if c in present] + sorted(set(present) - set(CAMERA_ORDER))


def fig_lift_matrix(pairs: pd.DataFrame) -> go.Figure:
    cams = _cams(set(pairs.a) | set(pairs.b))
    m = pairs.pivot(index="a", columns="b", values="lift").reindex(index=cams, columns=cams)
    decl = pairs.pivot(index="a", columns="b", values="declared").reindex(index=cams, columns=cams).fillna("")
    text = [
        [f"{v:.1f}{'*' if decl.loc[r, c] else ''}" if pd.notna(v) else "" for c, v in m.loc[r].items()] for r in cams
    ]
    fig = go.Figure(
        go.Heatmap(
            z=np.log10(m.clip(lower=0.5).to_numpy()),
            x=cams,
            y=cams,
            text=text,
            texttemplate="%{text}",
            colorscale="Viridis",
            zmin=0,
            zmax=2,
            colorbar=dict(title="lift", tickvals=[0, 1, 2], ticktext=["1×", "10×", "100×"]),
            hovertemplate="A=%{y}<br>B=%{x}<br>lift=%{text}<extra></extra>",
        )
    )
    fig.update_layout(
        title="Co-trigger lift: P(B within ±60 s | A) ÷ chance (★ = declared edge)",
        xaxis_title="B",
        yaxis_title="A",
        height=650,
        yaxis_autorange="reversed",
    )
    return fig


def fig_graph(sym: pd.DataFrame, min_lift: float = 5.0) -> go.Figure:
    """Empirical graph laid out roughly like the property (front at top)."""
    pos = {
        "Balcony": (2.0, 4.6),
        "Corner Junction": (4.0, 4.0),
        "Front Yard": (0.0, 4.0),
        "Walkway": (0.6, 3.4),
        "Front Door": (0.0, 2.8),
        "Gateway": (0.0, 1.6),
        "Backyard": (0.6, 1.0),
        "Back Alleyway": (4.0, 1.6),
        "Garage": (0.8, -0.4),
        "Back Gate": (-0.4, -1.0),
        "Entryway": (1.2, 2.8),
        "Front Entrance": (2.0, 2.6),
        "Back Entrance": (1.8, 1.2),
    }
    fig = go.Figure()
    e = sym[(sym.lift >= min_lift) | (sym.declared != "")]
    colors = {"overlap": "#2b8cbe", "adjacent": "#31a354", "external": "#fd8d3c", "": "#e7298a"}
    for r in e.itertuples():
        if r.a not in pos or r.b not in pos or not np.isfinite(r.lift):
            continue
        (x0, y0), (x1, y1) = pos[r.a], pos[r.b]
        weak = r.lift < min_lift
        fig.add_trace(
            go.Scatter(
                x=[x0, x1],
                y=[y0, y1],
                mode="lines",
                line=dict(
                    width=1 if weak else min(1 + np.log2(r.lift), 10),
                    color=colors[r.declared],
                    dash="dot" if weak else "solid",
                ),
                hoverinfo="text",
                text=f"{r.a} ↔ {r.b}: lift {r.lift:.1f} ({r.declared or 'undeclared'})",
                showlegend=False,
            )
        )
        fig.add_annotation(x=(x0 + x1) / 2, y=(y0 + y1) / 2, text=f"{r.lift:.0f}", showarrow=False, font=dict(size=10))
    fig.add_trace(
        go.Scatter(
            x=[pos[c][0] for c in pos],
            y=[pos[c][1] for c in pos],
            mode="markers+text",
            text=list(pos),
            textposition="top center",
            marker=dict(size=14, color="#444"),
            showlegend=False,
        )
    )
    for k, c in colors.items():
        fig.add_trace(
            go.Scatter(x=[None], y=[None], mode="lines", line=dict(color=c, width=4), name=k or "undeclared (observed)")
        )
    fig.update_layout(
        title=f"Empirical camera graph (solid: lift ≥ {min_lift:.0f}; dotted: declared but weaker). Front of house at top.",
        height=700,
        xaxis=dict(visible=False),
        yaxis=dict(visible=False),
    )
    return fig


def fig_streak_timeline(streaks: pd.DataFrame) -> go.Figure:
    s = streaks.copy()
    s["end_plot"] = s["end"].where(s["end"] - s["start"] > pd.Timedelta(hours=6), s["start"] + pd.Timedelta(hours=6))
    fig = px.timeline(
        s,
        x_start="start",
        x_end="end_plot",
        y="device",
        color="verdict",
        hover_data=["n_events", "span_h", "corroboration", "night_frac", "interval_cv", "fp_score"],
        category_orders={"device": _cams(set(s.device))},
        color_discrete_map={
            "likely false positive": "#d62728",
            "likely real activity": "#2ca02c",
            "uncertain": "#ff7f0e",
            "isolated (no informative neighbor)": "#999999",
            "possible dwell (person stayed in view)": "#9467bd",
        },
    )
    fig.update_layout(title="Long same-camera streaks (≥30 back-to-back triggers)", height=550)
    return fig


def fig_fp_start_hours(streaks: pd.DataFrame) -> go.Figure:
    s = streaks[streaks.verdict == "likely false positive"].copy()
    s["start_hour"] = s["start"].dt.hour + s["start"].dt.minute / 60
    fig = px.scatter(
        s,
        x="start",
        y="start_hour",
        color="device",
        size="n_events",
        size_max=25,
        hover_data=["n_events", "span_h", "corroboration"],
        category_orders={"device": _cams(set(s.device))},
    )
    fig.update_layout(
        title="When false-positive streaks start (recurring bands = lighting-driven, e.g. dusk/headlights)",
        yaxis=dict(title="start hour", range=[0, 24], dtick=3),
        height=500,
    )
    return fig


def fig_lag_profiles(lp: pd.DataFrame) -> go.Figure:
    pairs = list(dict.fromkeys(lp["pair"]))
    ncol = 3
    nrow = int(np.ceil(len(pairs) / ncol))
    from plotly.subplots import make_subplots

    fig = make_subplots(rows=nrow, cols=ncol, subplot_titles=pairs, shared_xaxes=True)
    for i, p in enumerate(pairs):
        g = lp[lp.pair == p]
        fig.add_trace(
            go.Bar(x=g.lag_s, y=g["count"], marker_color="#3182bd", showlegend=False),
            row=i // ncol + 1,
            col=i % ncol + 1,
        )
    fig.update_layout(
        title="Lag profiles: start(B) − start(A) for nearest B event (s). Peak at 0 = overlapping views; offset peak = walking transit; flat = no physical link",
        height=230 * nrow,
        bargap=0.05,
    )
    return fig


def fig_type_reliability(tr: pd.DataFrame) -> go.Figure:
    t = tr.sort_values("reliability")
    fig = go.Figure(
        go.Bar(
            x=t["reliability"],
            y=t["activity"],
            orientation="h",
            marker_color=np.where(
                t["reliability"] >= 0.8, "#2ca02c", np.where(t["reliability"] >= 0.4, "#ff7f0e", "#d62728")
            ),
            text=[f"{r:.0%}  ({n:,.0f} real / {c:,.0f} chance)" for r, n, c in zip(t.reliability, t.real, t.chance)],
            textposition="outside",
            cliponaxis=False,
        )
    )
    fig.update_layout(
        title="Activity type reliability: estimated fraction of matching episodes that are genuine movement",
        xaxis=dict(range=[0, 1.35], tickformat=".0%"),
        height=120 + 32 * len(t),
        margin=dict(l=260),
    )
    return fig


def fig_daily_heatmap(df: pd.DataFrame, title: str) -> go.Figure:
    dc = daily_counts(df)
    cams = _cams(dc.columns)
    dc = dc[cams]
    fig = go.Figure(
        go.Heatmap(
            z=np.log10(dc.T.to_numpy() + 1),
            x=dc.index,
            y=cams,
            colorscale="Magma",
            colorbar=dict(title="events/day", tickvals=[0, 1, 2, 3], ticktext=["0", "10", "100", "1000"]),
            hovertemplate="%{y}<br>%{x|%Y-%m-%d}<extra></extra>",
        )
    )
    fig.update_layout(title=title, height=450, yaxis_autorange="reversed")
    return fig


def fig_hourly(df: pd.DataFrame) -> go.Figure:
    h = df.groupby(["device", "hour"]).size().unstack(fill_value=0)
    h = h.div(h.sum(axis=1), axis=0).reindex(_cams(h.index))
    fig = go.Figure(go.Heatmap(z=h.to_numpy(), x=list(range(24)), y=list(h.index), colorscale="Blues"))
    fig.update_layout(
        title="Hour-of-day profile (excluding likely false positives; rows normalized)",
        height=450,
        yaxis_autorange="reversed",
        xaxis_title="hour",
    )
    return fig


def fig_lift_over_time(lt: pd.DataFrame) -> go.Figure:
    m = lt.pivot(index="pair", columns="month", values="lift")
    fig = go.Figure(
        go.Heatmap(
            z=np.log10(m.clip(lower=0.5).to_numpy()),
            x=list(m.columns),
            y=list(m.index),
            text=m.round(0).to_numpy(),
            texttemplate="%{text}",
            colorscale="Viridis",
            zmin=0,
            zmax=2,
            colorbar=dict(title="lift", tickvals=[0, 1, 2], ticktext=["1×", "10×", "100×"]),
        )
    )
    fig.update_layout(
        title="Monthly coupling lift per pair (re-aims, outages, swaps show as changes)", height=120 + 28 * len(m)
    )
    return fig


def _table(df: pd.DataFrame, n: int = 30, floatfmt: str = "{:.2f}") -> str:
    return df.head(n).to_html(index=False, float_format=lambda x: floatfmt.format(x), classes="tbl", border=0)


def write_report(out_dir: str, ctx: dict) -> str:
    os.makedirs(out_dir, exist_ok=True)
    figs = ctx["figs"]
    parts = [
        "<html><head><meta charset='utf-8'><title>Camera Activity Analysis</title>",
        "<script src='https://cdn.plot.ly/plotly-2.35.2.min.js'></script>",
        "<style>body{font-family:-apple-system,Helvetica,sans-serif;margin:24px;max-width:1400px}"
        ".tbl{border-collapse:collapse;font-size:12px}.tbl td,.tbl th{padding:3px 8px;border-bottom:1px solid #ddd;text-align:right}"
        ".tbl th{background:#f4f4f4}h2{margin-top:40px;border-bottom:2px solid #333}p.note{color:#555;max-width:900px}</style></head><body>",
        f"<h1>Camera Activity Analysis</h1><p>{ctx['summary']}</p>",
    ]
    for sec in ctx["sections"]:
        parts.append(f"<h2>{sec['title']}</h2>")
        if sec.get("note"):
            parts.append(f"<p class='note'>{sec['note']}</p>")
        for f in sec.get("figs", []):
            parts.append(figs[f].to_html(full_html=False, include_plotlyjs=False))
        for t in sec.get("tables", []):
            parts.append(t)
    parts.append("</body></html>")
    path = os.path.join(out_dir, "activity_report.html")
    with open(path, "w") as f:
        f.write("\n".join(parts))
    return path


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def run(videos: str, out_dir: str) -> dict:
    df = load_events(videos)

    streaks, likely_fp, _ = detect_false_positives(df)
    df["likely_fp"] = likely_fp
    fp_periods = merge_fp_periods(streaks)
    clean = df[~df.likely_fp]

    pairs = pair_coupling(clean)
    sym = symmetric_coupling(pairs)

    tracked = [(e.a, e.b) for e in topo.EDGES]
    for r in sym[(sym.declared == "") & (sym.lift >= 5)].itertuples():
        tracked.append((r.a, r.b))
    lt = coupling_over_time(clean, tracked)
    lp = lag_profiles(
        clean,
        [(e.a, e.b) for e in topo.EDGES if not topo.CAMERAS[e.a].indoor and not topo.CAMERAS[e.b].indoor]
        + [(r.a, r.b) for r in sym[(sym.declared == "") & (sym.lift >= 5)].head(6).itertuples()],
    )

    eps, ep = build_episodes(clean)
    # Imported here: activity_model imports helpers from this module
    from activity_model import ActivitySequenceModel

    model = ActivitySequenceModel().fit(clean)
    scores, _ = model.score(clean)
    eps = eps.merge(scores, on="episode", how="left")
    tt = model.transition_table()
    tr = transitions(clean, ep)
    mo = motifs(eps)
    dur = duration_context(clean, ep, eps)
    outs = outages(df)

    os.makedirs(out_dir, exist_ok=True)
    streaks.to_csv(os.path.join(out_dir, "streaks.csv"), index=False)
    fp_periods.to_csv(os.path.join(out_dir, "false_positive_periods.csv"), index=False)
    pairs.to_csv(os.path.join(out_dir, "pair_coupling.csv"), index=False)
    eps.to_csv(os.path.join(out_dir, "episodes.csv"), index=False)
    tr.to_csv(os.path.join(out_dir, "transitions.csv"), index=False)
    mo.to_csv(os.path.join(out_dir, "motifs.csv"), index=False)
    lt.to_csv(os.path.join(out_dir, "coupling_over_time.csv"), index=False)
    tt.to_csv(os.path.join(out_dir, "transition_reliability.csv"), index=False)
    model.type_reliability.to_csv(os.path.join(out_dir, "activity_type_reliability.csv"), index=False)
    model.sequence_reliability.to_csv(os.path.join(out_dir, "sequence_reliability.csv"), index=False)

    figs = {
        "daily": fig_daily_heatmap(df, "Daily events per camera (all events): availability, outages, bursts"),
        "daily_fp": fig_daily_heatmap(df[df.likely_fp], "Daily events flagged as likely false positives"),
        "streaks": fig_streak_timeline(streaks),
        "fp_hours": fig_fp_start_hours(streaks),
        "lags": fig_lag_profiles(lp),
        "lift": fig_lift_matrix(pairs),
        "graph": fig_graph(sym),
        "lift_time": fig_lift_over_time(lt),
        "hourly": fig_hourly(clean),
        "type_rel": fig_type_reliability(model.type_reliability),
    }

    undeclared = sym[(sym.declared == "") & (sym.lift >= 5)][["a", "b", "lift", "p_obs_max", "n_hit"]]
    weak_declared = sym[(sym.declared != "") & (sym.lift < 5)][["a", "b", "declared", "lift", "p_obs_max", "n_hit"]]
    verdicts = (
        streaks.groupby(["device", "verdict"])
        .agg(streaks=("n_events", "size"), events=("n_events", "sum"))
        .unstack("verdict", fill_value=0)
    )
    verdicts.columns = [f"{b} ({a})" for a, b in verdicts.columns]
    route_counts = (
        eps.loc[eps.activities != "", "activities"]
        .str.split("; ")
        .explode()
        .value_counts()
        .rename_axis("activity")
        .reset_index(name="episodes")
    )
    multi = eps[eps.n_cameras >= 2]

    show_streak_cols = [
        "device",
        "start",
        "end",
        "n_events",
        "span_h",
        "corroboration",
        "entry_exit_corroborated",
        "night_frac",
        "interval_cv",
        "median_dur_s",
        "fp_score",
        "verdict",
    ]
    sections = [
        dict(
            title="1. Data coverage",
            figs=["daily"],
            tables=[
                "<h3>Outages (busy outdoor cameras silent ≥ 4 days)</h3>"
                + (_table(outs, 50) if not outs.empty else "<p>none</p>")
            ],
            note="Each camera's history. Gaps are outages or hardware swaps; sudden density changes are re-aims or seasonal effects. "
            "Interior cameras only appear while armed, which happens when the house is empty.",
        ),
        dict(
            title="2. False positive streaks",
            figs=["streaks", "fp_hours", "daily_fp"],
            tables=[
                "<h3>Verdicts by camera</h3>" + verdicts.reset_index().to_html(index=False, classes="tbl", border=0),
                "<h3>Largest merged false-positive periods</h3>" + _table(fp_periods, 30),
                "<h3>Top streaks by FP score</h3>"
                + _table(streaks.sort_values("fp_score", ascending=False)[show_streak_cols], 40),
                "<h3>Long streaks judged real (corroborated by neighbors)</h3>"
                + _table(
                    streaks[streaks.verdict == "likely real activity"].sort_values("n_events", ascending=False)[
                        show_streak_cols
                    ],
                    20,
                ),
            ],
            note="A streak is a run of same-camera triggers, each starting within 5 min of the previous clip's end, with ≥30 events. "
            "<b>Corroboration</b> is the fraction of the streak's clips during which at least one neighboring camera also "
            "fired within ±60 s. Only <i>informative</i> neighbors count: cameras whose empirical lift with this one is ≥ 3, declared or not. Real people moving around set off neighbors; a trash can or a headlight seen by a single camera does not. "
            "<b>interval_cv</b> is low when retriggering is machine-regular. A daytime streak with no corroboration in the middle but corroboration at its start or end is labeled <i>possible dwell</i>: someone walked in, stayed in one view, and left.",
        ),
        dict(
            title="3. Empirical camera graph",
            figs=["graph", "lags", "lift"],
            tables=[
                "<h3>Strong couplings not in the declared topology</h3>" + _table(undeclared, 30),
                "<h3>Declared edges with weak coupling</h3>" + _table(weak_declared, 30),
                "<h3>Directed pairs (top by lift, n_hit ≥ 50)</h3>"
                + _table(
                    pairs[pairs.n_hit >= 50].sort_values("lift", ascending=False)[
                        ["a", "b", "declared", "lift", "p_obs", "p_null", "median_lag_s", "frac_b_after", "n_hit"]
                    ],
                    40,
                ),
            ],
            note="Lift is the probability that camera B fires within ±60 s of A, divided by the same probability after shifting B's events by "
            "whole days (±1..7). The shift keeps time-of-day and weekly rhythm, so lift isolates real spatial coupling. "
            "Likely false positives are excluded. <b>median_lag_s</b> > 0 means B usually fires after A; "
            "<b>frac_b_after</b> gives the direction of travel.",
        ),
        dict(
            title="4. Coupling over time",
            figs=["lift_time"],
            note="Monthly lift for declared edges plus strong undeclared ones. A pair that changes abruptly points to a camera re-aim "
            "(for example Balcony), an outage, or a sensitivity change.",
        ),
        dict(
            title="5. Movement transitions and activity types",
            tables=[
                "<h3>Activity types observed (episodes matching each type)</h3>" + _table(route_counts, 20, "{:.0f}"),
                "<h3>Most frequent first-appearance transitions A → B</h3>"
                + _table(tr[["a", "b", "declared", "n", "p_next", "median_lag_s"]], 40),
                "<h3>Most frequent multi-camera sequences</h3>"
                + _table(mo[["sequence", "count", "median_span_s", "median_hour", "night_frac", "activities"]], 40),
            ],
            note=f"Episodes chain triggers across all cameras until 20 s pass with nothing recording. {len(eps):,} episodes, of which "
            f"{len(multi):,} involve two or more cameras. Transitions and sequences use episodes shorter than 10 min, ordered by each "
            f"camera's first trigger.",
        ),
        dict(
            title="6. Activity reliability (sequence model)",
            figs=["type_rel"],
            tables=[
                "<h3>Activity types: real vs chance</h3>" + _table(model.type_reliability, 30),
                "<h3>Exact sequences: real vs chance</h3>" + _table(model.sequence_reliability, 40),
                "<h3>Transitions by lag: real vs chance (≥ 20 real)</h3>" + _table(tt, 50),
            ],
            note="Chance is estimated from surrogate histories. In each one, every camera's whole timeline is shifted by its own random "
            "5–60 min offset. That keeps each camera's rhythm and the 'household is busy this hour' effect, but breaks "
            "second-level cross-camera timing. Reliability = 1 − chance ÷ real is the estimated fraction of matching episodes that "
            "are genuine movement. Every episode in <code>episodes.csv</code> also gets a model score: a first-order Markov model "
            "over cameras and lag bins, real vs surrogate. Its <code>weakest_link</code> column names the transition most like chance. "
            "Use <code>min_reliability</code> in a story's <code>activity</code> block to keep only solid episodes.",
        ),
        dict(
            title="7. Clip durations in context",
            tables=[dur.reset_index().to_html(index=False, classes="tbl", border=0)],
            note="Clip duration when the camera fires alone versus as part of a multi-camera episode. Short clips that fire alone tend to "
            "be neighbor or road activity, or nuisance triggers. Long clips in multi-camera episodes are people moving through.",
        ),
        dict(title="8. Daily rhythm", figs=["hourly"]),
    ]
    summary = (
        f"{len(df):,} trigger events from {df.t.min():%Y-%m-%d} to {df.t.max():%Y-%m-%d} across {df.device.nunique()} cameras. "
        f"{len(streaks)} long streaks found; {df.likely_fp.sum():,} events ({df.likely_fp.mean():.1%}) flagged as likely false positives. "
        f"{len(eps):,} activity episodes ({len(multi):,} multi-camera)."
    )
    path = write_report(out_dir, dict(figs=figs, sections=sections, summary=summary))
    logger.info(f"Report: {path}")
    return dict(
        df=df,
        streaks=streaks,
        fp_periods=fp_periods,
        pairs=pairs,
        sym=sym,
        lt=lt,
        eps=eps,
        tr=tr,
        mo=mo,
        dur=dur,
        outages=outs,
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--videos", default=DEFAULT_VIDEOS)
    ap.add_argument("--out", default=None, help="Output directory (default: <videos dir>/activity_analysis)")
    a = ap.parse_args()
    out = a.out or os.path.join(os.path.dirname(a.videos), "activity_analysis")
    run(a.videos, out)


if __name__ == "__main__":
    main()
