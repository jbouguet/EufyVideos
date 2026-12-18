#!/usr/bin/env python3
"""
Police Event Clustering — Multi-Camera Correlation

Groups flagged videos from the cache into time-bounded "incidents" and
filters to those where ≥ N distinct cameras triggered within the same
time window.  This dramatically reduces single-camera noise (a parked
Jeep, intersection traffic) while preserving real police events that
appear on multiple cameras simultaneously.

Confirmed real events:
  2026-08-19  3 cameras (Back Gate, Front Yard, Garage)
  2026-11-10  1 camera  (Front Yard — foot patrol only; will appear as single-device)
  2026-11-22  2 cameras (Front Yard, Garage)

Usage examples:
  # Show all multi-camera incidents (default: 30-min window, ≥2 devices):
  python police_events.py

  # Wider time window, single-camera events included:
  python police_events.py --window 60 --min-devices 1

  # Filter to a date range:
  python police_events.py --start-date 2026-01-01 --end-date 2026-12-31

  # Generate a playlist of all qualifying incident videos:
  python police_events.py --playlist /path/to/incidents.m3u

  # Show ONLY events where ≥3 cameras fired:
  python police_events.py --min-devices 3

  # Include daytime front-only incidents (tier C, hidden by default):
  python police_events.py --min-tier C

Incident tiers
--------------
Since the Balcony re-aim (2026-11-09) Balcony sees the street, so passing
vehicles produce daytime Balcony + Front Yard flag clusters that are mostly
not visits. Real visits to the right neighbors almost always reach the
Garage / Back Gate cameras (driveway, service road). Each incident is tiered:

  A  includes an anchor camera (Garage or Back Gate)       → probable visit
  B  front cameras only, starting at night (16:30–07:00)   → possible visit
  C  front cameras only, daytime                           → mostly street traffic

The default report shows tiers A and B. Tier C still contains the occasional
real daytime visit to the front (e.g. 2026-12-02 09:32), so check it with
--min-tier C when looking for one.
"""

import argparse
from dataclasses import dataclass, field
from datetime import datetime, time
from typing import List, Optional, Sequence, Tuple

from logging_config import create_logger
from police_activity_cache import DEFAULT_CACHE_PATH, PoliceActivityCache, PoliceActivityRecord
from video_metadata import VideoMetadata

logger = create_logger(__name__)

ANCHOR_DEVICES: Tuple[str, ...] = ("Garage", "Back Gate")
NIGHT_START = time(16, 30)
NIGHT_END = time(7, 0)
TIER_LABELS = {"A": "rear camera", "B": "front, night", "C": "front, day"}


def is_night(t: time, start: time = NIGHT_START, end: time = NIGHT_END) -> bool:
    """True if t falls in the [start, end) window, which may wrap past midnight."""
    return (t >= start or t < end) if start > end else (start <= t < end)


# ---------------------------------------------------------------------------
# Data model
# ---------------------------------------------------------------------------


@dataclass
class PoliceIncident:
    """A cluster of flagged cache records within a contiguous time window."""

    records: List[PoliceActivityRecord] = field(default_factory=list)

    @property
    def start_time(self) -> str:
        return min(r.video_datetime for r in self.records)

    @property
    def end_time(self) -> str:
        return max(r.video_datetime for r in self.records)

    @property
    def duration_minutes(self) -> float:
        t0 = datetime.fromisoformat(self.start_time)
        t1 = datetime.fromisoformat(self.end_time)
        return (t1 - t0).total_seconds() / 60.0

    @property
    def devices(self) -> List[str]:
        return sorted(set(r.device for r in self.records))

    @property
    def device_count(self) -> int:
        return len(self.devices)

    @property
    def flag_count(self) -> int:
        return len(self.records)

    @property
    def best_confidence(self) -> float:
        return max(r.best_confidence for r in self.records)

    def filenames(self) -> List[str]:
        return [r.filename for r in self.records]

    def tier(
        self,
        anchor_devices: Sequence[str] = ANCHOR_DEVICES,
        night_start: time = NIGHT_START,
        night_end: time = NIGHT_END,
    ) -> str:
        """'A' if any anchor camera fired, else 'B' if it started at night, else 'C'."""
        if set(self.devices) & set(anchor_devices):
            return "A"
        start = datetime.fromisoformat(self.start_time).time()
        return "B" if is_night(start, night_start, night_end) else "C"


# ---------------------------------------------------------------------------
# Clustering
# ---------------------------------------------------------------------------


def cluster_flags(
    records: List[PoliceActivityRecord],
    window_minutes: int = 30,
) -> List[PoliceIncident]:
    """
    Group flagged records into time-adjacent clusters.

    Two consecutive records are merged into the same incident if the gap
    between their datetimes is ≤ window_minutes.  Records are sorted
    globally by time before clustering, so cameras are interleaved naturally.
    """
    flagged = sorted(
        [r for r in records if r.is_police],
        key=lambda r: r.video_datetime,
    )

    if not flagged:
        return []

    incidents: List[PoliceIncident] = []
    current = PoliceIncident(records=[flagged[0]])

    for rec in flagged[1:]:
        last_dt = datetime.fromisoformat(current.records[-1].video_datetime)
        this_dt = datetime.fromisoformat(rec.video_datetime)
        gap_minutes = (this_dt - last_dt).total_seconds() / 60.0
        if gap_minutes <= window_minutes:
            current.records.append(rec)
        else:
            incidents.append(current)
            current = PoliceIncident(records=[rec])

    incidents.append(current)
    return incidents


# ---------------------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------------------


def print_report(
    incidents: List[PoliceIncident],
    all_records: List[PoliceActivityRecord],
    window_minutes: int,
    min_devices: int,
    start_date: Optional[str],
    end_date: Optional[str],
    min_tier: str = "C",
    anchor_devices: Sequence[str] = ANCHOR_DEVICES,
    night_start: time = NIGHT_START,
    night_end: time = NIGHT_END,
) -> None:
    total_flags = sum(1 for r in all_records if r.is_police)
    multi = [inc for inc in incidents if inc.device_count >= min_devices]
    tiers = {id(inc): inc.tier(anchor_devices, night_start, night_end) for inc in multi}
    qualifying = [inc for inc in multi if tiers[id(inc)] <= min_tier]
    hidden = len(multi) - len(qualifying)

    date_label = f"{start_date or 'all'} → {end_date or 'now'}"
    print(f"\n{'='*78}")
    print("POLICE INCIDENTS — MULTI-CAMERA CORRELATION")
    print(f"  Date range  : {date_label}")
    print(f"  Time window : {window_minutes} min  |  Min cameras: {min_devices}")
    print(f"  Total flags : {total_flags:,}")
    print(f"  Incidents (all)      : {len(incidents):,}")
    print(f"  Incidents (≥{min_devices} camera{'s' if min_devices>1 else ''}) : {len(multi):,}")
    tier_counts = "  ".join(
        f"{t}={sum(1 for i in multi if tiers[id(i)] == t)} ({TIER_LABELS[t]})" for t in "ABC"
    )
    print(f"  Tiers       : {tier_counts}")
    print(
        f"  Shown       : tiers A..{min_tier} = {len(qualifying):,}"
        + (f"  ({hidden} hidden, use --min-tier C)" if hidden else "")
    )
    flags_in_qualifying = sum(inc.flag_count for inc in qualifying)
    if total_flags:
        print(
            f"  Flags in qualifying  : {flags_in_qualifying:,} "
            f"({100*flags_in_qualifying/total_flags:.1f}% of all flags)"
        )
    print(f"{'='*78}")

    if not qualifying:
        print("  No qualifying incidents found.")
        print(f"{'='*78}\n")
        return

    # Group by date for readability
    current_date = ""
    for inc in sorted(qualifying, key=lambda x: x.start_time):
        date_str = inc.start_time[:10]
        if date_str != current_date:
            current_date = date_str
            print(f"\n  {date_str}")

        dur = inc.duration_minutes
        dur_str = f"{dur:.0f}m" if dur >= 1 else "<1m"
        time_range = f"{inc.start_time[11:16]}–{inc.end_time[11:16]}"
        devices_str = ", ".join(inc.devices)
        print(
            f"    {tiers[id(inc)]}  {time_range} ({dur_str:>4})  "
            f"{'[' + str(inc.device_count) + ' cams]':>8}  "
            f"{devices_str:<52}  "
            f"{inc.flag_count:>3} flags  conf={inc.best_confidence:.2f}"
        )

    print(f"\n{'='*78}\n")


def print_day_report(
    all_records: List[PoliceActivityRecord],
    min_devices: int,
    start_date: Optional[str],
    end_date: Optional[str],
) -> None:
    """
    Day-level multi-camera view: aggregate flags per (day, device) and surface
    days where ≥ min_devices distinct cameras each fired at least once.

    Coarser than time-window clustering but more robust for sparse detections
    spread over hours (a police car visible from one camera at 7am and another
    at 2pm would be missed by a 30-min window but caught here).
    """
    from collections import defaultdict

    # Aggregate: day → device → (flag_count, best_conf)
    day_device: dict = defaultdict(lambda: defaultdict(lambda: {"flags": 0, "best_conf": 0.0}))
    for r in all_records:
        if not r.is_police:
            continue
        day = r.video_datetime[:10]
        entry = day_device[day][r.device]
        entry["flags"] += 1
        entry["best_conf"] = max(entry["best_conf"], r.best_confidence)

    qualifying_days = {
        day: devices
        for day, devices in day_device.items()
        if len(devices) >= min_devices
    }

    date_label = f"{start_date or 'all'} → {end_date or 'now'}"
    print(f"\n{'='*78}")
    print("POLICE DAYS — DAY-LEVEL MULTI-CAMERA VIEW")
    print(f"  Date range  : {date_label}")
    print(f"  Min cameras per day : {min_devices}")
    print(f"  Days with ≥{min_devices} cameras: {len(qualifying_days)}")
    print(f"{'='*78}")

    for day in sorted(qualifying_days):
        devices = qualifying_days[day]
        total_flags = sum(v["flags"] for v in devices.values())
        best_conf = max(v["best_conf"] for v in devices.values())
        device_summary = "  ".join(
            f"{dev}({v['flags']})" for dev, v in sorted(devices.items())
        )
        print(
            f"  {day}  [{len(devices)} cams]  "
            f"{device_summary:<60}  "
            f"{total_flags:>3} flags  conf={best_conf:.2f}"
        )

    print(f"{'='*78}\n")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Cluster police cache flags into multi-camera correlated incidents",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--cache", default=DEFAULT_CACHE_PATH)
    p.add_argument(
        "--window", type=int, default=30, metavar="MINUTES",
        help="Max gap between consecutive flags to merge into one incident",
    )
    p.add_argument(
        "--min-devices", type=int, default=2, metavar="N",
        help="Minimum distinct cameras required to surface an incident (1 = all)",
    )
    p.add_argument(
        "--min-tier", choices=["A", "B", "C"], default="B",
        help="Lowest incident tier to show: A = includes an anchor camera, "
             "B = also front-only at night, C = everything",
    )
    p.add_argument(
        "--anchor-devices", default=",".join(ANCHOR_DEVICES),
        help="Comma-separated cameras whose presence makes an incident tier A",
    )
    p.add_argument(
        "--night", default=f"{NIGHT_START:%H:%M}-{NIGHT_END:%H:%M}", metavar="HH:MM-HH:MM",
        help="Night window for tier B (may wrap past midnight)",
    )
    p.add_argument("--start-date", metavar="YYYY-MM-DD")
    p.add_argument("--end-date", metavar="YYYY-MM-DD")
    p.add_argument(
        "--by-day", action="store_true",
        help="Day-level view: surface dates where ≥min-devices cameras each fired "
             "(robust to sparse multi-hour events that a time window would miss)",
    )
    p.add_argument(
        "--playlist", metavar="PATH",
        help="Write an M3U playlist of all videos in qualifying incidents",
    )
    p.add_argument(
        "--config", default="analysis_config.yaml",
        help="YAML config (needed only when --playlist is used)",
    )
    return p.parse_args()


def main() -> None:
    args = parse_args()

    cache = PoliceActivityCache(args.cache).load()
    records = list(cache._records.values())

    # Apply date filter
    if args.start_date:
        records = [r for r in records if r.video_datetime[:10] >= args.start_date]
    if args.end_date:
        records = [r for r in records if r.video_datetime[:10] <= args.end_date]

    if args.by_day:
        print_day_report(
            all_records=records,
            min_devices=args.min_devices,
            start_date=args.start_date,
            end_date=args.end_date,
        )
        return

    anchors = [d.strip() for d in args.anchor_devices.split(",") if d.strip()]
    n0, n1 = (time.fromisoformat(x.strip()) for x in args.night.split("-"))

    incidents = cluster_flags(records, window_minutes=args.window)
    qualifying = [
        inc for inc in incidents
        if inc.device_count >= args.min_devices and inc.tier(anchors, n0, n1) <= args.min_tier
    ]

    print_report(
        incidents=incidents,
        all_records=records,
        window_minutes=args.window,
        min_devices=args.min_devices,
        start_date=args.start_date,
        end_date=args.end_date,
        min_tier=args.min_tier,
        anchor_devices=anchors,
        night_start=n0,
        night_end=n1,
    )

    if args.playlist:
        from video_analyzer import AnalysisConfig, VideoAnalyzer

        print("Loading video database for playlist …")
        cfg = AnalysisConfig.from_file(args.config)
        all_videos = VideoAnalyzer.load_videos_database(cfg.video_database_list)
        fn_to_video = {v.filename: v for v in all_videos}

        playlist_filenames = {
            r.filename
            for inc in qualifying
            for r in inc.records
        }
        playlist_videos = sorted(
            [fn_to_video[fn] for fn in playlist_filenames if fn in fn_to_video],
            key=lambda v: v.datetime_obj,
        )
        missing = sum(1 for fn in playlist_filenames if fn not in fn_to_video)
        VideoMetadata.export_videos_to_playlist_file(playlist_videos, args.playlist)
        print(f"Playlist: {len(playlist_videos)} videos → {args.playlist}")
        if missing:
            print(f"  ({missing} filenames not found in video database)")


if __name__ == "__main__":
    main()
