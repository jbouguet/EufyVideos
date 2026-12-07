#!/usr/bin/env python3
"""
Police Detection Module

Scans security video archives for police cars and officers using a two-stage pipeline:
  1. YOLO tags (pre-computed) identify car/truck/person detections per frame.
  2. CLIP zero-shot classification scores each detected crop against police-specific
     text prompts.

When no pre-computed tags are available the module falls back to whole-frame CLIP
classification on uniformly sampled frames (slower, but covers untreated archives).

Usage:
    # Standalone test on a single video
    python police_detector.py /path/to/video.mp4
"""

import csv
import json
import os
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional, Tuple

# Suppress ffmpeg HEVC decoder warnings ("[hevc @ ...] Could not find ref with POC N")
# that flood the terminal when decoding Eufy's H.265 streams. Harmless noise.
os.environ.setdefault("OPENCV_FFMPEG_CAPTURE_OPTIONS", "loglevel;quiet")

import cv2
import numpy as np
from PIL import Image
from tqdm import tqdm

try:
    import torch
    import clip

    CLIP_AVAILABLE = True
except ImportError:
    CLIP_AVAILABLE = False

try:
    from ultralytics import YOLO as _UltralyticsYOLO

    YOLO_AVAILABLE = True
except ImportError:
    YOLO_AVAILABLE = False

from logging_config import create_logger
from tag_processor import VideoTags
from video_metadata import VideoMetadata

logger = create_logger(__name__)

# ---------------------------------------------------------------------------
# CLIP text prompts
# ---------------------------------------------------------------------------
#
# Two distinct prompt sets serve different purposes:
#
# SCENE prompts  — used by process_video_direct() on full video frames.
#   Describe the WHOLE SCENE so CLIP compares "police situation" vs "ordinary
#   day".  Kept deliberately short (2 pos / 2 neg) so softmax probabilities
#   are balanced; more prompts bias the score mathematically even on neutral
#   images (each positive adds 1/N to the baseline score).
#
# CROP prompts  — used by process_video_with_tags() on YOLO-detected car /
#   person crops.  Describe the OBJECT directly.  Crops are already filtered
#   to the right class by YOLO, so these can be more specific without
#   introducing false positives from scene context.

# -- Full-frame / scene level --
# Prompts are anchored to SPECIFIC VISUAL FEATURES unique to police
# (light bar, livery, tactical uniform) rather than situational descriptions,
# because CLIP maps "street + cars + people" into the police concept regardless.
_POLICE_SCENE_POS = [
    "a police car with a light bar of blue and red lights mounted on the roof",
    "a police officer in a dark navy uniform with a badge and tactical duty belt",
    "police vehicles with POLICE markings and emergency lights at a residence",
]
_POLICE_SCENE_NEG = [
    "privately owned cars parked in a residential driveway or on the street",
    "a person in casual clothing such as shorts or a t-shirt walking near a house",
    "ordinary residential vehicles and pedestrians with no police or emergency lights",
]

# -- Crop level: police car --
_POLICE_CAR_POS = [
    "a police patrol car or police SUV with a light bar on top",
    "a black and white police cruiser with police markings",
]
_POLICE_CAR_NEG = [
    "a regular civilian car with no police markings",
    "a delivery van, taxi, or ordinary private vehicle",
]

# -- Crop level: police officer --
_POLICE_OFFICER_POS = [
    "a police officer in a dark blue uniform with badge, gun belt, and equipment",
    "a law enforcement officer in full duty uniform",
]
_POLICE_OFFICER_NEG = [
    "a person in casual street clothes with no uniform or equipment",
    "a delivery driver or worker in ordinary work clothing",
]

# Classes from YOLO tags that are candidates for police car / officer detection
_CAR_CLASSES = {"car", "truck", "bus"}
_PERSON_CLASSES = {"person"}


@dataclass
class PoliceEvent:
    """One detected instance of police presence in a video frame."""

    video_path: str
    device: str
    video_datetime: str  # ISO 8601 from video filename
    frame_number: int
    event_type: str  # "police_car" | "police_officer"
    confidence: float
    # Bounding box in pixel coords; (0, 0, width, height) when scanning full frame
    bbox_x1: int
    bbox_y1: int
    bbox_x2: int
    bbox_y2: int

    def to_dict(self) -> Dict[str, Any]:
        return {
            "video_path": self.video_path,
            "device": self.device,
            "video_datetime": self.video_datetime,
            "frame_number": self.frame_number,
            "event_type": self.event_type,
            "confidence": round(self.confidence, 4),
            "bbox_x1": self.bbox_x1,
            "bbox_y1": self.bbox_y1,
            "bbox_x2": self.bbox_x2,
            "bbox_y2": self.bbox_y2,
        }


@dataclass
class PoliceDetectorConfig:
    """Tunable parameters for the police detection pipeline."""

    # Thresholds for CROP classification (both pre-computed tags and inline YOLO paths).
    police_car_threshold: float = 0.60
    # Officer detection disabled for now — dark-clothed civilians cause too many
    # false positives at any threshold below ~0.85.  Set below 1.0 to re-enable.
    police_officer_threshold: float = 1.0

    # Minimum number of independent crop detections required to flag a video.
    # 1 = single above-threshold crop flags the video (high recall).
    min_flagged_frames: int = 1

    # Per-device threshold overrides (keys = exact device names).
    per_device_car_threshold: Dict[str, float] = field(default_factory=dict)
    per_device_officer_threshold: Dict[str, float] = field(default_factory=dict)

    # Minimum bbox area in pixels to skip tiny/distant objects.
    # 14,000 ≈ a 118×118 px crop — filters edge-of-frame specks where CLIP
    # lacks sufficient detail, while keeping full-frame pedestrian detections.
    min_bbox_area_px: int = 14000

    # Sample one frame every N frames when no pre-computed tags exist
    frame_stride_no_tags: int = 30

    # Padding around bounding boxes before CLIP crop (fraction of bbox side)
    crop_padding: float = 0.1

    # Lightweight YOLO model used for inline detection in process_video_direct()
    yolo_model: str = "yolo11n.pt"

    def car_threshold_for(self, device: str) -> float:
        return self.per_device_car_threshold.get(device, self.police_car_threshold)

    def officer_threshold_for(self, device: str) -> float:
        return self.per_device_officer_threshold.get(device, self.police_officer_threshold)


class PoliceDetector:
    """
    Detects police cars and officers in security footage via CLIP zero-shot classification.

    Two-stage pipeline:
      • With YOLO tags  → extract per-detection crops; classify each with CLIP.
      • Without tags    → sample full frames; classify each full frame with CLIP.
    """

    def __init__(self, config: Optional[PoliceDetectorConfig] = None):
        if not CLIP_AVAILABLE:
            raise ImportError(
                "CLIP and torch are required.\n"
                "Install: pip install git+https://github.com/openai/CLIP.git"
            )
        if not YOLO_AVAILABLE:
            raise ImportError(
                "ultralytics is required for inline YOLO detection.\n"
                "Install: pip install ultralytics"
            )

        self.config = config or PoliceDetectorConfig()

        import torch

        self.device = (
            "mps"
            if torch.backends.mps.is_available()
            else ("cuda" if torch.cuda.is_available() else "cpu")
        )
        logger.info(f"Loading CLIP ViT-B/32 on {self.device}")
        self._model, self._preprocess = clip.load("ViT-B/32", device=self.device)
        self._model.eval()

        # Pre-encode crop-level text prompts once
        self._car_features, self._n_car_pos = self._encode_prompts(
            _POLICE_CAR_POS, _POLICE_CAR_NEG
        )
        self._person_features, self._n_person_pos = self._encode_prompts(
            _POLICE_OFFICER_POS, _POLICE_OFFICER_NEG
        )
        logger.info("CLIP model ready.")

        # Lightweight YOLO for inline per-frame detection (process_video_direct path)
        logger.info(f"Loading YOLO model: {self.config.yolo_model}")
        self._yolo = _UltralyticsYOLO(self.config.yolo_model)
        logger.info("YOLO model ready.")

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _encode_prompts(
        self, positive: List[str], negative: List[str]
    ) -> Tuple[Any, int]:
        import torch

        tokens = clip.tokenize(positive + negative).to(self.device)
        with torch.no_grad():
            features = self._model.encode_text(tokens)
            features = features / features.norm(dim=-1, keepdim=True)
        return features, len(positive)

    def _classify(self, image: Image.Image, event_type: str) -> float:
        """Return police confidence score [0, 1] for a crop PIL image."""
        import torch

        img_tensor = self._preprocess(image).unsqueeze(0).to(self.device)
        with torch.no_grad():
            img_feat = self._model.encode_image(img_tensor)
            img_feat = img_feat / img_feat.norm(dim=-1, keepdim=True)

            if event_type == "police_car":
                text_feat, n_pos = self._car_features, self._n_car_pos
            else:
                text_feat, n_pos = self._person_features, self._n_person_pos

            probs = (100.0 * img_feat @ text_feat.T).softmax(dim=-1)
            return probs[0, :n_pos].sum().item()

    def _padded_crop(
        self, frame: np.ndarray, x1: int, y1: int, x2: int, y2: int
    ) -> Image.Image:
        """Extract a padded crop from a BGR frame."""
        h, w = frame.shape[:2]
        pad_x = int(self.config.crop_padding * max(x2 - x1, 1))
        pad_y = int(self.config.crop_padding * max(y2 - y1, 1))
        cx1 = max(0, x1 - pad_x)
        cy1 = max(0, y1 - pad_y)
        cx2 = min(w, x2 + pad_x)
        cy2 = min(h, y2 + pad_y)
        crop = frame[cy1:cy2, cx1:cx2]
        if crop.size == 0:
            crop = frame
        return Image.fromarray(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def process_video_with_tags(
        self, video: VideoMetadata, global_tags: VideoTags
    ) -> List[PoliceEvent]:
        """
        Scan one video using its pre-computed YOLO tags.

        Only frames that have at least one car/truck/bus or person detection are
        visited, keeping I/O minimal on large archives.
        """
        events: List[PoliceEvent] = []
        all_tags = global_tags.tags or {}

        if video.filename not in all_tags:
            return events

        file_tags = all_tags[video.filename]

        # Build frame → [(class, x1, y1, x2, y2)] index
        car_frames: Dict[int, List[Tuple[int, int, int, int]]] = {}
        person_frames: Dict[int, List[Tuple[int, int, int, int]]] = {}

        for frame_num, frame_tags in file_tags.items():
            for tag in frame_tags.values():
                label = tag.get("value", "")
                bb = tag.get("bounding_box", {})
                if not bb:
                    continue
                x1, y1, x2, y2 = bb.get("x1", 0), bb.get("y1", 0), bb.get("x2", 0), bb.get("y2", 0)
                if (x2 - x1) * (y2 - y1) < self.config.min_bbox_area_px:
                    continue
                if label in _CAR_CLASSES:
                    car_frames.setdefault(frame_num, []).append((x1, y1, x2, y2))
                elif label in _PERSON_CLASSES:
                    person_frames.setdefault(frame_num, []).append((x1, y1, x2, y2))

        if not car_frames and not person_frames:
            return events

        cap = cv2.VideoCapture(video.full_path)
        if not cap.isOpened():
            logger.warning(f"Cannot open: {video.full_path}")
            return events

        try:
            for frame_num in sorted(set(list(car_frames) + list(person_frames))):
                cap.set(cv2.CAP_PROP_POS_FRAMES, frame_num)
                ret, frame = cap.read()
                if not ret:
                    continue

                car_thr = self.config.car_threshold_for(video.device)
                officer_thr = self.config.officer_threshold_for(video.device)

                for x1, y1, x2, y2 in car_frames.get(frame_num, []):
                    crop = self._padded_crop(frame, x1, y1, x2, y2)
                    score = self._classify(crop, "police_car")
                    if score >= car_thr:
                        events.append(
                            PoliceEvent(
                                video_path=video.full_path,
                                device=video.device,
                                video_datetime=video.datetime_obj.isoformat(),
                                frame_number=frame_num,
                                event_type="police_car",
                                confidence=score,
                                bbox_x1=x1,
                                bbox_y1=y1,
                                bbox_x2=x2,
                                bbox_y2=y2,
                            )
                        )

                for x1, y1, x2, y2 in person_frames.get(frame_num, []):
                    crop = self._padded_crop(frame, x1, y1, x2, y2)
                    score = self._classify(crop, "police_officer")
                    if score >= officer_thr:
                        events.append(
                            PoliceEvent(
                                video_path=video.full_path,
                                device=video.device,
                                video_datetime=video.datetime_obj.isoformat(),
                                frame_number=frame_num,
                                event_type="police_officer",
                                confidence=score,
                                bbox_x1=x1,
                                bbox_y1=y1,
                                bbox_x2=x2,
                                bbox_y2=y2,
                            )
                        )
        finally:
            cap.release()

        return events

    # COCO class IDs relevant to police detection
    _YOLO_PERSON_CLS = {0}           # person
    _YOLO_CAR_CLS = {2, 5, 7}        # car, bus, truck

    def process_video_direct(self, video: VideoMetadata) -> List[PoliceEvent]:
        """
        Scan one video without pre-computed YOLO tags.

        For each sampled frame: run lightweight YOLO to detect cars/trucks/buses
        and persons, then run CLIP on each qualifying crop.  This avoids the
        full-frame scene classification that produced 100% false-positive rates
        on ordinary residential security camera footage.

        A video is flagged only when at least `config.min_flagged_frames`
        independent crop detections exceed the relevant threshold.
        """
        events: List[PoliceEvent] = []
        cap = cv2.VideoCapture(video.full_path)
        if not cap.isOpened():
            logger.warning(f"Cannot open: {video.full_path}")
            return events

        car_thr = self.config.car_threshold_for(video.device)
        officer_thr = self.config.officer_threshold_for(video.device)

        try:
            frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

            for frame_num in range(0, frame_count, self.config.frame_stride_no_tags):
                cap.set(cv2.CAP_PROP_POS_FRAMES, frame_num)
                ret, frame = cap.read()
                if not ret:
                    continue

                # Run YOLO restricted to person / car / bus / truck classes
                yolo_results = self._yolo(
                    frame,
                    classes=list(self._YOLO_PERSON_CLS | self._YOLO_CAR_CLS),
                    verbose=False,
                )

                for box in yolo_results[0].boxes:
                    cls_id = int(box.cls.item())
                    x1, y1, x2, y2 = (int(v.item()) for v in box.xyxy[0])
                    if (x2 - x1) * (y2 - y1) < self.config.min_bbox_area_px:
                        continue

                    crop = self._padded_crop(frame, x1, y1, x2, y2)

                    if cls_id in self._YOLO_PERSON_CLS:
                        score = self._classify(crop, "police_officer")
                        if score >= officer_thr:
                            events.append(
                                PoliceEvent(
                                    video_path=video.full_path,
                                    device=video.device,
                                    video_datetime=video.datetime_obj.isoformat(),
                                    frame_number=frame_num,
                                    event_type="police_officer",
                                    confidence=score,
                                    bbox_x1=x1,
                                    bbox_y1=y1,
                                    bbox_x2=x2,
                                    bbox_y2=y2,
                                )
                            )
                    else:
                        score = self._classify(crop, "police_car")
                        if score >= car_thr:
                            events.append(
                                PoliceEvent(
                                    video_path=video.full_path,
                                    device=video.device,
                                    video_datetime=video.datetime_obj.isoformat(),
                                    frame_number=frame_num,
                                    event_type="police_car",
                                    confidence=score,
                                    bbox_x1=x1,
                                    bbox_y1=y1,
                                    bbox_x2=x2,
                                    bbox_y2=y2,
                                )
                            )
        finally:
            cap.release()

        if len(events) < self.config.min_flagged_frames:
            events = []

        return events

    def search(
        self,
        videos: List[VideoMetadata],
        global_tags: Optional[VideoTags] = None,
    ) -> List[PoliceEvent]:
        """
        Scan a list of videos and return all police events found, sorted by datetime.

        If global_tags is provided, tagged videos use the fast crop-based path;
        untagged videos fall back to direct frame scanning.
        """
        all_events: List[PoliceEvent] = []
        tagged_filenames = set(global_tags.filenames) if global_tags else set()

        logger.info(
            f"Police scan: {len(videos)} videos "
            f"({len(tagged_filenames & {v.filename for v in videos})} with YOLO tags)"
        )

        for video in tqdm(videos, desc="Police scan", unit="video"):
            try:
                if global_tags and video.filename in tagged_filenames:
                    events = self.process_video_with_tags(video, global_tags)
                else:
                    events = self.process_video_direct(video)

                if events:
                    logger.info(
                        f"  {video.filename}: {len(events)} event(s) "
                        f"({[e.event_type for e in events]})"
                    )
                all_events.extend(events)
            except Exception as exc:
                logger.warning(f"Skipping {video.filename}: {exc}")

        all_events.sort(key=lambda e: e.video_datetime)
        logger.info(f"Police scan complete: {len(all_events)} total events.")
        return all_events

    # ------------------------------------------------------------------
    # Output helpers
    # ------------------------------------------------------------------

    @staticmethod
    def save_playlist(
        events: List[PoliceEvent],
        all_videos: List[VideoMetadata],
        path: str,
    ) -> None:
        """
        Write an M3U playlist containing the unique videos that had police detections,
        sorted by recording datetime.  Load the resulting .m3u file in VLC to review.
        """
        detected_paths = {e.video_path for e in events}
        # Preserve datetime order; all_videos is already sorted by the database loader
        playlist_videos = [v for v in all_videos if v.full_path in detected_paths]
        # Fallback dedup in case all_videos order differs
        seen: set = set()
        unique_videos: List[VideoMetadata] = []
        for v in playlist_videos:
            if v.full_path not in seen:
                seen.add(v.full_path)
                unique_videos.append(v)
        VideoMetadata.export_videos_to_playlist_file(unique_videos, path)
        logger.info(f"Playlist: {len(unique_videos)} videos → {path}")

    @staticmethod
    def save_csv(events: List[PoliceEvent], path: str) -> None:
        if not events:
            logger.info("No events to save (CSV).")
            return
        rows = [e.to_dict() for e in events]
        with open(path, "w", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
        logger.info(f"Saved {len(events)} events → {path}")

    @staticmethod
    def save_json(events: List[PoliceEvent], path: str) -> None:
        with open(path, "w") as fh:
            json.dump([e.to_dict() for e in events], fh, indent=2)
        logger.info(f"Saved {len(events)} events → {path}")

    @staticmethod
    def print_summary(events: List[PoliceEvent]) -> None:
        if not events:
            print("No police events detected.")
            return

        # Deduplicate to one entry per video (best confidence)
        by_video: Dict[str, List[PoliceEvent]] = {}
        for e in events:
            by_video.setdefault(e.video_path, []).append(e)

        print(f"\n{'='*70}")
        print(f"POLICE DETECTION SUMMARY  —  {len(events)} detections in {len(by_video)} videos")
        print(f"{'='*70}")
        for path, evs in sorted(by_video.items(), key=lambda x: x[1][0].video_datetime):
            best = max(evs, key=lambda e: e.confidence)
            types = set(e.event_type for e in evs)
            print(
                f"  {best.video_datetime[:19]}  {best.device:<22} "
                f"{', '.join(sorted(types)):<18}  "
                f"best={best.confidence:.2f}  ({len(evs)} det)"
            )
        print(f"{'='*70}\n")


# ---------------------------------------------------------------------------
# Quick CLI smoke-test
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import sys

    if len(sys.argv) < 2:
        print("Usage: python police_detector.py <video.mp4>")
        sys.exit(1)

    from video_metadata import VideoMetadata

    path = sys.argv[1]
    video = VideoMetadata(full_path=path)
    detector = PoliceDetector()
    events = detector.process_video_direct(video)
    PoliceDetector.print_summary(events)
