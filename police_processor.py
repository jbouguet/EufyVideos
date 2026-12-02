#!/usr/bin/env python3
"""
Police Activity Processor

Incrementally scans security videos for police presence and maintains a
persistent per-video cache (police_activity_cache.csv).

Already-processed videos are always skipped, so any date range can be
re-run safely to resume interrupted work.

Usage examples:

  # Show cache status (no scanning):
  python police_processor.py --show-status

  # Show what WOULD be processed without doing it:
  python police_processor.py --start-date 2026-10-01 --end-date 2026-10-07 --dry-run

  # Process one week:
  python police_processor.py --start-date 2026-10-01 --end-date 2026-10-07

  # Process a full month (can be interrupted and resumed):
  python police_processor.py --start-date 2026-08-01 --end-date 2026-08-31

  # Compact the cache file (removes duplicate rows after many runs):
  python police_processor.py --compact
"""

import argparse
import logging
import os
import sys
from typing import List, Optional

from logging_config import create_logger, set_logger_level_and_format
from police_activity_cache import (
    DEFAULT_CACHE_PATH,
    POLICE_DEVICES,
    PoliceActivityCache,
    reset_global_cache,
)
from police_detector import PoliceDetector, PoliceDetectorConfig
from video_analyzer import AnalysisConfig, VideoAnalyzer
from video_filter import DateRange, VideoFilter, VideoSelector
from video_metadata import VideoMetadata

logger = create_logger(__name__)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Incrementally scan security videos for police activity",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--config", default="analysis_config.yaml")
    p.add_argument("--cache", default=DEFAULT_CACHE_PATH, help="Cache CSV path")
    p.add_argument("--start-date", metavar="YYYY-MM-DD", help="Earliest date to process")
    p.add_argument("--end-date", metavar="YYYY-MM-DD", help="Latest date to process")
    p.add_argument(
        "--devices",
        nargs="+",
        default=POLICE_DEVICES,
        metavar="DEVICE",
        help="Devices to process",
    )
    p.add_argument(
        "--show-status",
        action="store_true",
        help="Print cache status and exit (no scanning)",
    )
    p.add_argument(
        "--dry-run",
        action="store_true",
        help="Show what would be processed without running detection",
    )
    p.add_argument(
        "--compact",
        action="store_true",
        help="Deduplicate the cache file and exit",
    )
    p.add_argument(
        "--recalibrate",
        nargs=2,
        action="append",
        metavar=("DEVICE", "THRESHOLD"),
        help=(
            "Retroactively raise the confidence threshold for a device without "
            "re-running detection. Any cached is_police=True entry for DEVICE with "
            "best_confidence < THRESHOLD is demoted to is_police=False. "
            "Can be repeated for multiple devices. Example: "
            "--recalibrate 'Corner Junction' 0.95 --recalibrate Balcony 0.80"
        ),
    )
    p.add_argument(
        "--playlist",
        metavar="PATH",
        help="Generate a VLC .m3u playlist of flagged videos and exit (use with --start-date/--end-date to filter)",
    )
    p.add_argument(
        "--car-threshold", type=float, default=None,
        help="CLIP threshold for police_car (default: PoliceDetectorConfig.police_car_threshold)",
    )
    p.add_argument(
        "--person-threshold", type=float, default=None,
        help="CLIP threshold for police_officer (default: PoliceDetectorConfig.police_officer_threshold)",
    )
    p.add_argument("--debug", action="store_true")
    return p.parse_args()


def load_videos(config_path: str) -> List[VideoMetadata]:
    cfg = AnalysisConfig.from_file(config_path)
    return VideoAnalyzer.load_videos_database(cfg.video_database_list)


def process_videos(
    videos: List[VideoMetadata],
    cache: PoliceActivityCache,
    detector: PoliceDetector,
    global_tags=None,
) -> None:
    """
    Scan each video, record the result in cache immediately after each video.
    Already-processed videos are silently skipped.
    """
    to_process = cache.unprocessed_videos(videos)
    total = len(to_process)
    logger.info(
        f"To process: {total:,}  (skipping {len(videos) - total:,} already cached)"
    )
    if total == 0:
        print("All videos in this range are already in the cache.")
        return

    flagged_this_run = 0
    for i, video in enumerate(to_process, 1):
        try:
            if global_tags and video.filename in (global_tags.filenames or []):
                events = detector.process_video_with_tags(video, global_tags)
            else:
                events = detector.process_video_direct(video)

            is_police = len(events) > 0
            best_conf = max((e.confidence for e in events), default=0.0)
            event_types = list({e.event_type for e in events})

            cache.mark(
                filename=video.filename,
                device=video.device,
                video_datetime=video.datetime_obj.isoformat(),
                is_police=is_police,
                best_confidence=best_conf,
                event_types=event_types,
            )

            if is_police:
                flagged_this_run += 1
                logger.info(
                    f"  [{i}/{total}] POLICE  {video.filename}"
                    f"  conf={best_conf:.2f}  {event_types}"
                )
            elif i % 50 == 0:
                logger.info(f"  [{i}/{total}] {flagged_this_run} flagged so far")

        except Exception as exc:
            logger.warning(f"  [{i}/{total}] ERROR {video.filename}: {exc}")

    print(
        f"\nDone: {total:,} videos processed, "
        f"{flagged_this_run:,} flagged ({100*flagged_this_run/total:.1f}%)."
    )


def main() -> None:
    args = parse_args()

    if args.debug:
        set_logger_level_and_format(logger, level=logging.DEBUG, extended_format=True)

    # Load cache
    cache = PoliceActivityCache(args.cache).load()

    # --compact: deduplicate file and exit
    if args.compact:
        cache.compact()
        return

    # --recalibrate: retroactively apply higher per-device thresholds and exit
    if args.recalibrate:
        for device, threshold_str in args.recalibrate:
            threshold = float(threshold_str)
            before = sum(
                1 for r in cache._records.values()
                if r.device == device and r.is_police
            )
            demoted = 0
            for rec in list(cache._records.values()):
                if rec.device == device and rec.is_police and rec.best_confidence < threshold:
                    cache.mark(
                        filename=rec.filename,
                        device=rec.device,
                        video_datetime=rec.video_datetime,
                        is_police=False,
                        best_confidence=rec.best_confidence,
                        event_types=[],
                    )
                    demoted += 1
            print(
                f"  {device}: {before} flags → {before - demoted} remain "
                f"(demoted {demoted}, threshold={threshold})"
            )
        cache.compact()
        reset_global_cache()
        return

    # Load full video database (needed for --show-status coverage info too)
    print("Loading video database …")
    all_videos = load_videos(args.config)
    print(f"Total videos in database: {len(all_videos):,}")

    # --show-status: print report and exit
    if args.show_status:
        cache.show_status(all_videos)
        return

    # --playlist: generate M3U from cache and exit
    if args.playlist:
        from video_metadata import VideoMetadata
        fn_to_video = {v.filename: v for v in all_videos}
        # Collect flagged records, optionally filtered by date range
        flagged = [
            r for r in cache._records.values()
            if r.is_police
            and (not args.start_date or r.video_datetime[:10] >= args.start_date)
            and (not args.end_date or r.video_datetime[:10] <= args.end_date)
            and (not args.devices or r.device in args.devices)
        ]
        flagged.sort(key=lambda r: r.video_datetime)
        playlist_videos = [fn_to_video[r.filename] for r in flagged if r.filename in fn_to_video]
        missing = sum(1 for r in flagged if r.filename not in fn_to_video)
        VideoMetadata.export_videos_to_playlist_file(playlist_videos, args.playlist)
        date_label = f"{args.start_date or 'all'} → {args.end_date or 'now'}"
        print(
            f"Playlist: {len(playlist_videos)} videos [{date_label}] → {args.playlist}"
        )
        if missing:
            print(f"  ({missing} flagged records had no matching video in DB)")
        return

    if not args.start_date:
        print("Error: --start-date is required unless using --show-status or --compact.")
        sys.exit(1)

    # Filter to target devices and date range
    selector = VideoSelector(
        devices=args.devices,
        date_range=DateRange(start=args.start_date, end=args.end_date),
    )
    candidate_videos = VideoFilter.by_selectors(all_videos, [selector])
    unprocessed = cache.unprocessed_videos(candidate_videos)

    date_label = f"{args.start_date} → {args.end_date or 'now'}"
    print(
        f"\nRange [{date_label}], devices={len(args.devices)}: "
        f"{len(candidate_videos):,} videos matched, "
        f"{len(candidate_videos) - len(unprocessed):,} already cached, "
        f"{len(unprocessed):,} to process."
    )

    if args.dry_run:
        print("\n--dry-run: listing unprocessed videos (no detection run):")
        for v in unprocessed[:50]:
            print(f"  {v.datetime_obj.strftime('%Y-%m-%d %H:%M:%S')}  {v.device:<22}  {v.filename}")
        if len(unprocessed) > 50:
            print(f"  … and {len(unprocessed) - 50} more.")
        return

    if not unprocessed:
        return

    # Run detection — only override thresholds if explicitly passed on the CLI
    det_config = PoliceDetectorConfig()
    if args.car_threshold is not None:
        det_config.police_car_threshold = args.car_threshold
    if args.person_threshold is not None:
        det_config.police_officer_threshold = args.person_threshold
    detector = PoliceDetector(det_config)
    process_videos(unprocessed, cache, detector)

    # Invalidate the global cache singleton so VideoSelector picks up new data
    reset_global_cache()

    # Print updated status
    cache.show_status(all_videos)


if __name__ == "__main__":
    main()
