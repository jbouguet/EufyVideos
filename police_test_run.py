#!/usr/bin/env python3
"""
Regression test: police detection on confirmed police-incident stories.

Confirmed events:
  2026-08-19  Police cars + officers  (Back Gate, Garage, Front Yard  07:22-10:00)
  2026-11-10  Officers on foot only   (Front Yard 19:45-19:50) — not expected to pass
  2026-11-22  Police cars             (Garage, Front Yard  20:43-20:56)

Run from EufyVideos/:
  python police_test_run.py
"""

import os
import sys

from logging_config import create_logger, set_logger_level_and_format
from police_detector import PoliceDetector, PoliceDetectorConfig
from video_analyzer import AnalysisConfig, VideoAnalyzer
from video_filter import DateRange, TimeRange, VideoFilter, VideoSelector

logger = create_logger(__name__)

OUTPUT_DIR = "/Users/GZ5MCM/Documents/EufySecurityVideos/stories/police"
CONFIG_FILE = "analysis_config.yaml"

STORIES = [
    {
        "name": "2026-08-19 - Police cars + officers",
        "expect_detections": True,
        "selector": VideoSelector(
            date_range=DateRange(start="2026-08-19", end="2026-08-19"),
            time_range=TimeRange(start="07:22:00", end="10:00:00"),
            devices=["Front Yard", "Garage", "Back Gate"],
        ),
    },
    {
        "name": "2026-11-10 - Officers on foot (car-only detector: expect miss)",
        "expect_detections": False,
        "selector": VideoSelector(
            date_range=DateRange(start="2026-11-10", end="2026-11-10"),
            time_range=TimeRange(start="19:45:00", end="19:50:00"),
            devices=["Front Yard"],
        ),
    },
    {
        "name": "2026-11-22 - Police cars",
        "expect_detections": True,
        "selector": VideoSelector(
            date_range=DateRange(start="2026-11-22", end="2026-11-22"),
            time_range=TimeRange(start="20:43:00", end="20:56:00"),
        ),
    },
]


def main():
    import logging
    set_logger_level_and_format(logger, level=logging.INFO, extended_format=False)

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # Load full video database
    print(f"Loading video database from {CONFIG_FILE} …")
    analysis_cfg = AnalysisConfig.from_file(CONFIG_FILE)
    all_videos = VideoAnalyzer.load_videos_database(analysis_cfg.video_database_list)
    print(f"Total videos in database: {len(all_videos)}")

    # Load YOLO tags if available
    global_tags = None
    if analysis_cfg.tag_database_files:
        print(f"Loading tag database ({len(analysis_cfg.tag_database_files)} file(s)) …")
        global_tags = VideoAnalyzer.load_tags_database(analysis_cfg.tag_database_files)
        if global_tags:
            global_tags.to_videos(all_videos)
            print(f"Tag database: {global_tags.stats}")

    detector = PoliceDetector(PoliceDetectorConfig())

    passed = failed = 0
    for story in STORIES:
        name = story["name"]
        selector = story["selector"]
        expect = story["expect_detections"]
        print(f"\n{'─'*60}")
        print(f"Story: {name}")

        videos = VideoFilter.by_selectors(all_videos, [selector])
        print(f"  Videos matched: {len(videos)}")
        for v in videos:
            print(f"    {v.datetime_obj.strftime('%Y-%m-%d %H:%M:%S')}  {v.device:<22}  {v.filename}")

        if not videos:
            print("  → No videos to scan.")
            continue

        events = detector.search(videos, global_tags=global_tags)

        # Save per-story results
        slug = name.replace(" ", "_").replace("/", "-")
        csv_path = os.path.join(OUTPUT_DIR, f"{slug}_police_events.csv")
        json_path = os.path.join(OUTPUT_DIR, f"{slug}_police_events.json")
        playlist_path = os.path.join(OUTPUT_DIR, f"{slug}_police_events.m3u")
        PoliceDetector.save_playlist(events, videos, playlist_path)
        PoliceDetector.save_csv(events, csv_path)
        PoliceDetector.save_json(events, json_path)
        PoliceDetector.print_summary(events)

        got = len(events) > 0
        if got == expect:
            print(f"  PASS (expected detections={expect})")
            passed += 1
        else:
            print(f"  {'FAIL' if expect else 'NOTE'} (expected detections={expect}, got {len(events)} events)")
            failed += 1

    print(f"\n{'='*60}")
    print(f"Results: {passed} passed, {failed} {'failed' if failed else 'failed'}.")
    print("Note: Nov-10 foot-patrol miss is expected — car-only detector.")

    print("\nDone.")


if __name__ == "__main__":
    main()
