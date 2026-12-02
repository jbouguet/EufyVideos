#!/usr/bin/env python3
"""
Police Search Script  [DEPRECATED — use police_processor.py instead]

This script predates the incremental WAL-cache pipeline.  It does not resume
interrupted runs and uses stale per-device thresholds.  It is kept only for
reference.

Replacement:
  python police_processor.py --start-date YYYY-MM-DD [--end-date YYYY-MM-DD]
  python police_processor.py --show-status
  python police_processor.py --playlist /path/to/output.m3u
"""

import argparse
import logging
import os
import sys
from typing import List, Optional

from logging_config import create_logger, set_logger_level_and_format
from police_activity_cache import POLICE_DEVICES
from police_detector import PoliceDetector, PoliceDetectorConfig
from tag_processor import VideoTags
from video_analyzer import AnalysisConfig, VideoAnalyzer
from video_filter import DateRange, VideoFilter, VideoSelector

logger = create_logger(__name__)

DEFAULT_DEVICES = POLICE_DEVICES

# Two years before today (2026-11-25)
DEFAULT_START_DATE = "2024-11-25"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Scan security footage for police cars and officers",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument(
        "--config",
        default="analysis_config.yaml",
        help="Path to analysis_config.yaml",
    )
    p.add_argument(
        "--start-date",
        default=DEFAULT_START_DATE,
        metavar="YYYY-MM-DD",
        help="Earliest recording date to include",
    )
    p.add_argument(
        "--end-date",
        default=None,
        metavar="YYYY-MM-DD",
        help="Latest recording date to include (default: no upper bound)",
    )
    p.add_argument(
        "--output-dir",
        default="/Users/GZ5MCM/Documents/EufySecurityVideos/stories/police",
        help="Directory to write results",
    )
    p.add_argument(
        "--devices",
        nargs="+",
        default=DEFAULT_DEVICES,
        metavar="DEVICE",
        help="Camera device names to include",
    )
    p.add_argument(
        "--no-tags",
        action="store_true",
        help="Ignore pre-computed YOLO tags and scan raw frames directly",
    )
    p.add_argument(
        "--car-threshold",
        type=float,
        default=0.45,
        help="CLIP confidence threshold for police_car detection",
    )
    p.add_argument(
        "--person-threshold",
        type=float,
        default=0.35,
        help="CLIP confidence threshold for police_officer detection",
    )
    p.add_argument("--debug", action="store_true", help="Enable verbose debug logging")
    return p.parse_args()


def main() -> None:
    args = parse_args()

    if args.debug:
        set_logger_level_and_format(logger, level=logging.DEBUG, extended_format=True)

    os.makedirs(args.output_dir, exist_ok=True)

    # ------------------------------------------------------------------
    # 1. Load video database via the existing analysis config
    # ------------------------------------------------------------------
    logger.info(f"Loading analysis config from: {args.config}")
    analysis_cfg = AnalysisConfig.from_file(args.config)

    all_videos = VideoAnalyzer.load_videos_database(analysis_cfg.video_database_list)
    logger.info(f"Total videos in database: {len(all_videos)}")

    # ------------------------------------------------------------------
    # 2. Load pre-computed YOLO tags (unless --no-tags)
    # ------------------------------------------------------------------
    global_tags: Optional[VideoTags] = None
    if not args.no_tags and analysis_cfg.tag_database_files:
        logger.info(
            f"Loading tag database ({len(analysis_cfg.tag_database_files)} file(s))…"
        )
        global_tags = VideoAnalyzer.load_tags_database(analysis_cfg.tag_database_files)
        if global_tags:
            global_tags.to_videos(all_videos)
            logger.info(f"Tag database stats: {global_tags.stats}")
    elif args.no_tags:
        logger.info("--no-tags: skipping YOLO tag database, using direct frame scan.")
    else:
        logger.info("No tag_database_files configured; using direct frame scan.")

    # ------------------------------------------------------------------
    # 3. Filter to target devices and date range
    # ------------------------------------------------------------------
    selector = VideoSelector(
        devices=args.devices,
        date_range=DateRange(start=args.start_date, end=args.end_date),
    )
    filtered = VideoFilter.by_selectors(all_videos, [selector])
    logger.info(
        f"Videos matching devices={args.devices} "
        f"and dates [{args.start_date} → {args.end_date or 'now'}]: {len(filtered)}"
    )

    if not filtered:
        logger.warning("No videos matched the filter criteria. Exiting.")
        sys.exit(0)

    # ------------------------------------------------------------------
    # 4. Run police detection
    # ------------------------------------------------------------------
    det_config = PoliceDetectorConfig(
        police_car_threshold=args.car_threshold,
        police_officer_threshold=args.person_threshold,
    )
    detector = PoliceDetector(det_config)
    events = detector.search(filtered, global_tags=global_tags)

    # ------------------------------------------------------------------
    # 5. Save results
    # ------------------------------------------------------------------
    csv_path = os.path.join(args.output_dir, "police_events.csv")
    json_path = os.path.join(args.output_dir, "police_events.json")

    PoliceDetector.save_csv(events, csv_path)
    PoliceDetector.save_json(events, json_path)
    PoliceDetector.print_summary(events)

    print(f"\nResults saved to:\n  {csv_path}\n  {json_path}\n")


if __name__ == "__main__":
    main()
