#!/usr/bin/env python3
"""
Activity filter for stories: keep only videos that belong to cross-camera
activity episodes of selected types, optionally above a reliability score.

Episodes are computed from the *full* video database (all cameras), so a
story that selects only some devices still sees the whole movement context.
The computation (false-positive detection, episodes, sequence model) runs
once per database and is cached for all stories in the run.

YAML (story level, next to `selectors`):

    - name: 'Front door visitors, reliable only'
      selectors:
        - date_range: {start: '2026-11-01', end: '2026-12-31'}
      activity:
        types: ['street -> front door', 'front door -> street']   # any of (see camera_topology.ACTIVITY_TYPES)
        sequences: ['Corner Junction -> Front Door']               # optional custom ordered patterns (OR'ed with types)
        min_cameras: 2                                             # optional
        max_cameras: 6                                             # optional
        min_reliability: 0.8                                       # optional; single-camera episodes have none and fail it
        max_duration_s: 600                                        # optional; drop long chained episodes
        exclude_false_positives: true                              # default true

Selectors and activity are AND'ed: selectors pick the dates/devices, the
activity block keeps the videos whose episode matches.
"""

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

import camera_topology as topo
from activity_analysis import build_episodes, detect_false_positives, prepare_events
from activity_model import ActivitySequenceModel
from logging_config import create_logger
from video_metadata import VideoMetadata

logger = create_logger(__name__)


def _parse_sequence(s: Any) -> Tuple[str, ...]:
    """'A -> B -> C' (or 'A → B'), or an already-split list of camera names."""
    if isinstance(s, (list, tuple)):
        return tuple(str(c).strip() for c in s)
    for sep in ("→", "->"):
        s = s.replace(sep, "|")
    return tuple(p.strip() for p in s.split("|") if p.strip())


class ActivityIndex:
    """
    Episode/false-positive/reliability index over a whole video database.

    Attributes:
        events:   one row per unique filename: device, t, likely_fp, episode (NaN if FP)
        episodes: one row per episode: sequence, activities, n_cameras, reliability, ...
        model:    fitted ActivitySequenceModel
    """

    _cache: Dict[Tuple[int, int], "ActivityIndex"] = {}

    def __init__(self, videos: List[VideoMetadata]):
        raw = pd.DataFrame(
            {
                "filename": [v.filename for v in videos],
                "device": [v.device for v in videos],
                "t": pd.to_datetime([v.datetime for v in videos]),
                "Duration": [v.duration.total_seconds() for v in videos],
            }
        ).drop_duplicates("filename")
        df = prepare_events(raw)
        _, likely_fp, _ = detect_false_positives(df)
        df["likely_fp"] = likely_fp
        clean = df[~df.likely_fp]

        eps, ep = build_episodes(clean)
        self.model = ActivitySequenceModel().fit(clean)
        scores, _ = self.model.score(clean)
        self.episodes = eps.merge(scores, on="episode", how="left").set_index("episode")
        df["episode"] = ep.reindex(df.index)
        self.events = df.set_index("filename")[["device", "t", "likely_fp", "episode"]]

    @classmethod
    def get(cls, videos_database: List[VideoMetadata]) -> "ActivityIndex":
        key = (id(videos_database), len(videos_database))
        if key not in cls._cache:
            logger.info(f"Building activity index over {len(videos_database):,} videos")
            cls._cache[key] = cls(videos_database)
        return cls._cache[key]


@dataclass
class ActivityFilter:
    types: List[str] = field(default_factory=list)
    sequences: List[Tuple[str, ...]] = field(default_factory=list)
    min_cameras: int = 1
    max_cameras: Optional[int] = None
    min_reliability: Optional[float] = None
    max_duration_s: Optional[float] = None
    exclude_false_positives: bool = True

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "ActivityFilter":
        cls.validate_dict(d)
        types = d.get("types", [])
        seqs = d.get("sequences", [])
        return cls(
            types=[types] if isinstance(types, str) else list(types),
            sequences=[_parse_sequence(s) for s in ([seqs] if isinstance(seqs, str) else seqs)],
            min_cameras=int(d.get("min_cameras", 1)),
            max_cameras=d.get("max_cameras"),
            min_reliability=d.get("min_reliability"),
            max_duration_s=d.get("max_duration_s"),
            exclude_false_positives=bool(d.get("exclude_false_positives", True)),
        )

    @staticmethod
    def validate_dict(d: Dict[str, Any]) -> None:
        if not isinstance(d, dict):
            raise ValueError("'activity' must be a mapping")
        allowed = {
            "types",
            "sequences",
            "min_cameras",
            "max_cameras",
            "min_reliability",
            "max_duration_s",
            "exclude_false_positives",
        }
        unknown = set(d) - allowed
        if unknown:
            raise ValueError(f"Unknown 'activity' keys: {sorted(unknown)}. Allowed: {sorted(allowed)}")
        types = d.get("types", [])
        for t in [types] if isinstance(types, str) else types:
            if t not in topo.ACTIVITY_TYPES:
                raise ValueError(f"Unknown activity type '{t}'. Known types: {list(topo.ACTIVITY_TYPES)}")
        seqs = d.get("sequences", [])
        for s in [seqs] if isinstance(seqs, str) else seqs:
            bad = [c for c in _parse_sequence(s) if c not in topo.CAMERAS]
            if bad:
                raise ValueError(f"Unknown camera(s) {bad} in activity sequence '{s}'")
        r = d.get("min_reliability")
        if r is not None and not (0.0 <= float(r) <= 1.0):
            raise ValueError("'min_reliability' must be between 0 and 1")

    def matching_episodes(self, episodes: pd.DataFrame) -> pd.Index:
        """Episode ids (index of `episodes`) that satisfy this filter."""
        m = episodes["n_cameras"] >= self.min_cameras
        if self.max_cameras is not None:
            m &= episodes["n_cameras"] <= self.max_cameras
        if self.max_duration_s is not None:
            m &= episodes["span_s"] <= self.max_duration_s
        if self.min_reliability is not None:
            m &= episodes["reliability"].fillna(-1) >= self.min_reliability
        if self.types or self.sequences:
            labels = episodes["activities"].fillna("").str.split("; ")
            pat = labels.map(lambda ls: any(t in ls for t in self.types))
            if self.sequences:
                custom = [topo.ActivityType(name="custom", sequence=s) for s in self.sequences]
                pat |= episodes["sequence"].map(lambda seq: any(a.matches(seq.split(" → ")) for a in custom))
            m &= pat
        return episodes.index[m]

    def apply(self, videos: List[VideoMetadata], videos_database: List[VideoMetadata]) -> List[VideoMetadata]:
        if not videos:
            return videos
        index = ActivityIndex.get(videos_database)
        ev = index.events
        keep_eps = set(self.matching_episodes(index.episodes))
        trivial = not (self.types or self.sequences) and self.min_cameras <= 1 and self.max_cameras is None
        trivial &= self.min_reliability is None and self.max_duration_s is None
        fp_map = ev["likely_fp"].to_dict()
        ep_map = ev["episode"].to_dict()
        out = []
        for v in videos:
            fp = fp_map.get(v.filename)
            if fp is None:
                continue
            if fp:
                if not self.exclude_false_positives and trivial:
                    out.append(v)
                continue
            if trivial or ep_map[v.filename] in keep_eps:
                out.append(v)
        logger.info(
            f"Activity filter: {len(videos):,} -> {len(out):,} videos ({len(keep_eps):,} matching episodes in the full history)"
        )
        return out

    def log_str(self) -> List[str]:
        parts = []
        if self.types:
            parts.append(f"types = {self.types}")
        if self.sequences:
            parts.append(f"sequences = {[' -> '.join(s) for s in self.sequences]}")
        if self.min_cameras > 1:
            parts.append(f"min_cameras = {self.min_cameras}")
        if self.max_cameras is not None:
            parts.append(f"max_cameras = {self.max_cameras}")
        if self.max_duration_s is not None:
            parts.append(f"max_duration_s = {self.max_duration_s}")
        if self.min_reliability is not None:
            parts.append(f"min_reliability = {self.min_reliability}")
        parts.append(f"exclude_false_positives = {self.exclude_false_positives}")
        return parts
