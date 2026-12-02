#!/usr/bin/env python3
"""
Police Activity Cache

Persistent per-video police detection index stored as a CSV file.
Each row represents one processed video; three logical states:
  - Not in cache  → Unknown (never scanned)
  - is_police=True  → flagged
  - is_police=False → clean (scanned, nothing found)

Uses an append-only WAL write strategy: mark() appends a row immediately
(crash-safe). On load(), last row wins for duplicate filenames. Call
compact() periodically to deduplicate the file.

The module-level get_global_cache() returns a lazily-loaded singleton used
by VideoSelector for the police_activity filter.
"""

import csv
import os
from dataclasses import dataclass
from datetime import datetime
from typing import Dict, List, Optional, Set

from logging_config import create_logger

logger = create_logger(__name__)

# ---------------------------------------------------------------------------
# Canonical device list for police activity scanning
# ---------------------------------------------------------------------------

POLICE_DEVICES: List[str] = [
    "Back Gate",
    "Garage",
    "Corner Junction",
    "Balcony",
    "Front Yard",
]

DEFAULT_CACHE_PATH = (
    "/Users/GZ5MCM/Documents/EufySecurityVideos/record/police_activity_cache.csv"
)

_FIELDNAMES = [
    "filename",
    "device",
    "video_datetime",
    "is_police",
    "best_confidence",
    "event_types",
    "processed_at",
]


# ---------------------------------------------------------------------------
# Data record
# ---------------------------------------------------------------------------


@dataclass
class PoliceActivityRecord:
    filename: str
    device: str
    video_datetime: str   # ISO 8601, from video filename
    is_police: bool
    best_confidence: float
    event_types: str      # comma-separated e.g. "police_car,police_officer"
    processed_at: str     # ISO 8601, wall-clock time of processing

    def to_dict(self) -> Dict:
        return {
            "filename": self.filename,
            "device": self.device,
            "video_datetime": self.video_datetime,
            "is_police": str(self.is_police),
            "best_confidence": round(self.best_confidence, 4),
            "event_types": self.event_types,
            "processed_at": self.processed_at,
        }

    @classmethod
    def from_dict(cls, d: Dict) -> "PoliceActivityRecord":
        return cls(
            filename=d["filename"],
            device=d["device"],
            video_datetime=d["video_datetime"],
            is_police=str(d["is_police"]).lower() == "true",
            best_confidence=float(d.get("best_confidence", 0.0)),
            event_types=d.get("event_types", ""),
            processed_at=d.get("processed_at", ""),
        )


# ---------------------------------------------------------------------------
# Cache class
# ---------------------------------------------------------------------------


class PoliceActivityCache:
    """
    In-memory index of per-video police detection results, backed by a CSV file.

    Write pattern: mark() appends one row immediately (WAL / crash-safe).
    Read pattern:  load() reads all rows; last row per filename wins.
    Maintenance:   compact() rewrites the file deduplicating rows.
    """

    def __init__(self, path: str = DEFAULT_CACHE_PATH):
        self.path = path
        self._records: Dict[str, PoliceActivityRecord] = {}

    # ------------------------------------------------------------------
    # I/O
    # ------------------------------------------------------------------

    def load(self) -> "PoliceActivityCache":
        if not os.path.exists(self.path):
            logger.info(f"Cache file not found (new cache): {self.path}")
            return self
        with open(self.path, newline="", encoding="utf-8") as fh:
            for row in csv.DictReader(fh):
                rec = PoliceActivityRecord.from_dict(row)
                self._records[rec.filename] = rec  # last row wins
        logger.info(f"Loaded {len(self._records):,} records from {self.path}")
        return self

    def mark(
        self,
        filename: str,
        device: str,
        video_datetime: str,
        is_police: bool,
        best_confidence: float,
        event_types: List[str],
    ) -> None:
        """Record the result for one video and immediately append to the CSV."""
        rec = PoliceActivityRecord(
            filename=filename,
            device=device,
            video_datetime=video_datetime,
            is_police=is_police,
            best_confidence=best_confidence,
            event_types=",".join(sorted(set(event_types))) if event_types else "",
            processed_at=datetime.now().isoformat(timespec="seconds"),
        )
        self._records[filename] = rec
        needs_header = not os.path.exists(self.path)
        os.makedirs(os.path.dirname(self.path), exist_ok=True)
        with open(self.path, "a", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=_FIELDNAMES)
            if needs_header:
                writer.writeheader()
            writer.writerow(rec.to_dict())

    def compact(self) -> None:
        """Rewrite file removing duplicate rows (keeps last state per filename)."""
        sorted_records = sorted(
            self._records.values(), key=lambda r: r.video_datetime
        )
        with open(self.path, "w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=_FIELDNAMES)
            writer.writeheader()
            for rec in sorted_records:
                writer.writerow(rec.to_dict())
        logger.info(f"Compacted: {len(sorted_records):,} unique records → {self.path}")

    # ------------------------------------------------------------------
    # Queries
    # ------------------------------------------------------------------

    def is_processed(self, filename: str) -> bool:
        return filename in self._records

    def get(self, filename: str) -> Optional[PoliceActivityRecord]:
        return self._records.get(filename)

    def flagged_filenames(self) -> Set[str]:
        return {r.filename for r in self._records.values() if r.is_police}

    def unprocessed_videos(self, videos: list) -> list:
        return [v for v in videos if not self.is_processed(v.filename)]

    # ------------------------------------------------------------------
    # Reporting
    # ------------------------------------------------------------------

    def stats(self) -> Dict:
        total = len(self._records)
        flagged = sum(1 for r in self._records.values() if r.is_police)
        by_device: Dict[str, Dict] = {}
        by_date: Dict[str, Dict] = {}
        for r in self._records.values():
            # by device
            d = by_device.setdefault(r.device, {"processed": 0, "flagged": 0})
            d["processed"] += 1
            if r.is_police:
                d["flagged"] += 1
            # by date
            day = r.video_datetime[:10]
            dd = by_date.setdefault(day, {"processed": 0, "flagged": 0})
            dd["processed"] += 1
            if r.is_police:
                dd["flagged"] += 1
        return {
            "total_processed": total,
            "flagged": flagged,
            "clean": total - flagged,
            "by_device": by_device,
            "by_date": by_date,
        }

    def show_status(self, all_videos: Optional[list] = None) -> None:
        """Print a human-readable status report to stdout."""
        s = self.stats()
        total = s["total_processed"]
        flagged = s["flagged"]
        rate_str = (
            f"  ({100 * flagged / total:.1f}% of processed)" if total else ""
        )

        print(f"\n{'=' * 68}")
        print("POLICE ACTIVITY CACHE STATUS")
        print(f"  Cache: {self.path}")
        print(f"  Total processed : {total:>8,}")
        print(f"  Flagged (police): {flagged:>8,}{rate_str}")
        print(f"  Clean           : {s['clean']:>8,}")

        if all_videos is not None:
            from video_metadata import VideoMetadata  # avoid circular import
            target = [v for v in all_videos if v.device in POLICE_DEVICES]
            unproc = sum(1 for v in target if not self.is_processed(v.filename))
            pct = 100 * (len(target) - unproc) / len(target) if target else 0
            print(
                f"  Unprocessed (target devices): {unproc:,} of {len(target):,} "
                f"({pct:.1f}% done)"
            )

        print(f"\n  {'Device':<24} {'Processed':>10}  {'Flagged':>8}  {'Rate':>6}")
        print(f"  {'-' * 54}")
        for device in POLICE_DEVICES:
            d = s["by_device"].get(device, {"processed": 0, "flagged": 0})
            rate = f"{100 * d['flagged'] / d['processed']:.1f}%" if d["processed"] else "—"
            print(
                f"  {device:<24} {d['processed']:>10,}  {d['flagged']:>8,}  {rate:>6}"
            )

        # Calendar: days with any police activity
        police_days = sorted(
            [(day, v) for day, v in s["by_date"].items() if v["flagged"] > 0]
        )
        if police_days:
            print(f"\n  Days with police detections ({len(police_days)} days):")
            for day, v in police_days:
                bar_len = min(v["flagged"], 30)
                bar = "█" * bar_len
                print(
                    f"  {day}  {v['flagged']:>4} flagged / {v['processed']:>5} processed  {bar}"
                )
        else:
            print("\n  No days with police detections in cache yet.")

        print(f"{'=' * 68}\n")


# ---------------------------------------------------------------------------
# Module-level singleton for VideoSelector
# ---------------------------------------------------------------------------

_global_cache: Optional[PoliceActivityCache] = None


def get_global_cache(path: str = DEFAULT_CACHE_PATH) -> PoliceActivityCache:
    """Return (and lazily load) the module-level cache singleton."""
    global _global_cache
    if _global_cache is None:
        _global_cache = PoliceActivityCache(path).load()
    return _global_cache


def reset_global_cache() -> None:
    """Force a reload on the next get_global_cache() call (useful after processing)."""
    global _global_cache
    _global_cache = None
