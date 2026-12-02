#!/usr/bin/env python3
"""
Diagnostic: validate the inline-YOLO + crop-CLIP detection pipeline on
known quiet days and known police days.

Calls process_video_direct() on each test video and reports detection counts
so you can see whether the pipeline catches real police events without
triggering on ordinary residential footage.

Usage:
  python police_diagnose.py
"""

from video_analyzer import AnalysisConfig, VideoAnalyzer
from video_filter import DateRange, TimeRange, VideoFilter, VideoSelector
from police_detector import PoliceDetector, PoliceDetectorConfig

MAX_VIDEOS = 8

TESTS = [
    # --- Quiet days (expect 0 detections) ---
    {"label": "QUIET  Oct-01 Front Yard",      "expect": "quiet",  "device": "Front Yard",
     "date": "2026-10-01", "t_start": None,       "t_end": None},
    {"label": "QUIET  Oct-01 Garage",           "expect": "quiet",  "device": "Garage",
     "date": "2026-10-01", "t_start": None,       "t_end": None},
    {"label": "QUIET  Oct-01 Back Gate",        "expect": "quiet",  "device": "Back Gate",
     "date": "2026-10-01", "t_start": None,       "t_end": None},
    # --- Known police days (expect >= 1 video detected) ---
    {"label": "POLICE Aug-19 Front Yard",       "expect": "police", "device": "Front Yard",
     "date": "2026-08-19", "t_start": "07:22:00", "t_end": "10:00:00"},
    {"label": "POLICE Aug-19 Garage",           "expect": "police", "device": "Garage",
     "date": "2026-08-19", "t_start": "07:22:00", "t_end": "10:00:00"},
    {"label": "POLICE Aug-19 Back Gate",        "expect": "police", "device": "Back Gate",
     "date": "2026-08-19", "t_start": "07:22:00", "t_end": "10:00:00"},
    {"label": "POLICE Nov-22 Garage",           "expect": "police", "device": "Garage",
     "date": "2026-11-22", "t_start": "20:43:00", "t_end": "20:56:00"},
    {"label": "POLICE Nov-22 Front Yard",       "expect": "police", "device": "Front Yard",
     "date": "2026-11-22", "t_start": "20:43:00", "t_end": "20:56:00"},
]


def main():
    print("Loading video database …")
    cfg = AnalysisConfig.from_file("analysis_config.yaml")
    all_videos = VideoAnalyzer.load_videos_database(cfg.video_database_list)

    print("Loading detector (CLIP + YOLO) …")
    detector = PoliceDetector(PoliceDetectorConfig())

    print()
    print(f"{'Test':<40}  {'Videos':>6}  {'Detected':>8}  {'Events':>7}  "
          f"{'BestConf':>9}  {'Result'}")
    print("-" * 90)

    for test in TESTS:
        sel = VideoSelector(
            devices=[test["device"]],
            date_range=DateRange(start=test["date"], end=test["date"]),
            time_range=(
                TimeRange(start=test["t_start"], end=test["t_end"])
                if test["t_start"] else None
            ),
        )
        videos = VideoFilter.by_selectors(all_videos, [sel])[:MAX_VIDEOS]

        total_events = 0
        detected_videos = 0
        best_conf = 0.0

        for video in videos:
            events = detector.process_video_direct(video)
            if events:
                detected_videos += 1
                total_events += len(events)
                best_conf = max(best_conf, max(e.confidence for e in events))

        expect = test["expect"]
        if expect == "quiet":
            status = "OK " if detected_videos == 0 else "FP "
        else:
            status = "OK " if detected_videos > 0 else "MISS"

        print(
            f"  {test['label']:<38}  {len(videos):>6}  {detected_videos:>8}  "
            f"{total_events:>7}  {best_conf:>9.3f}  {status}"
        )

    print()


if __name__ == "__main__":
    main()
