#!/usr/bin/env python3
"""
Generate VLC playlists from existing police_events.json files  [DEPRECATED]

This one-off script was used before the cache-based pipeline existed.
Use the --playlist flag of police_processor.py instead:

  python police_processor.py --playlist /path/to/output.m3u [--start-date YYYY-MM-DD]
"""

import json
import os

from video_analyzer import AnalysisConfig, VideoAnalyzer
from video_metadata import VideoMetadata
from police_detector import PoliceDetector, PoliceEvent
from logging_config import create_logger

logger = create_logger(__name__)

OUTPUT_DIR = "/Users/GZ5MCM/Documents/EufySecurityVideos/stories/police"
CONFIG_FILE = "analysis_config.yaml"

JSON_FILES = [
    "2026-11-22_-_Police_visit_police_events.json",
    "2026-08-19_-_Greg_Almost-Arrest_police_events.json",
]


def load_events(json_path: str):
    with open(json_path) as f:
        rows = json.load(f)
    return [
        PoliceEvent(
            video_path=r["video_path"],
            device=r["device"],
            video_datetime=r["video_datetime"],
            frame_number=r["frame_number"],
            event_type=r["event_type"],
            confidence=r["confidence"],
            bbox_x1=r["bbox_x1"],
            bbox_y1=r["bbox_y1"],
            bbox_x2=r["bbox_x2"],
            bbox_y2=r["bbox_y2"],
        )
        for r in rows
    ]


def main():
    print("Loading video database …")
    analysis_cfg = AnalysisConfig.from_file(CONFIG_FILE)
    all_videos = VideoAnalyzer.load_videos_database(analysis_cfg.video_database_list)
    # Build a lookup by full_path for fast matching
    path_to_video = {v.full_path: v for v in all_videos}

    for json_name in JSON_FILES:
        json_path = os.path.join(OUTPUT_DIR, json_name)
        if not os.path.exists(json_path):
            print(f"Not found, skipping: {json_path}")
            continue

        events = load_events(json_path)
        playlist_path = json_path.replace(".json", ".m3u")

        # Collect unique VideoMetadata in datetime order
        seen: set = set()
        playlist_videos = []
        for e in events:
            if e.video_path not in seen:
                seen.add(e.video_path)
                vm = path_to_video.get(e.video_path)
                if vm:
                    playlist_videos.append(vm)
                else:
                    # Video not in DB (e.g. drive unmounted) — build a minimal entry
                    playlist_videos.append(VideoMetadata(full_path=e.video_path))

        VideoMetadata.export_videos_to_playlist_file(playlist_videos, playlist_path)
        print(f"  {len(playlist_videos)} videos → {playlist_path}")


if __name__ == "__main__":
    main()
