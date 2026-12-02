#!/usr/bin/env python3
"""
VLM-Based Officer Detection  [SKELETON — resume when API access is available]

Motivation
----------
CLIP zero-shot classification cannot distinguish uniformed police officers from
dark-clothed civilians at security-camera resolution.  Quiet-day pedestrians
and confirmed officers both score ~0.98-0.99 under every CLIP prompt variant
tested (see police_officer_diagnose.py).

A Vision Language Model (Claude Haiku) can reason about visual cues — badge,
duty belt, gun holster, structured uniform, radio — that CLIP maps to the same
embedding space as "dark clothing."  Diagnostic crops from the Nov-10 2026
foot-patrol event (two officers side-by-side, single officer back view with
duty belt visible) are saved at /tmp/officer_crops/ and /tmp/quiet_crops/ for
testing.

Pipeline
--------
  1. YOLO detects persons in each sampled frame  (class 0, bbox ≥ min_area)
  2. Crop each person bbox (with padding)
  3. Send crop as base64 JPEG to Claude Haiku with a structured JSON prompt
  4. Parse {"is_officer": bool, "confidence": float, "cues": [...]}
  5. Flag video if any crop returns is_officer=True above threshold

Generalisation note
-------------------
The same two-stage YOLO→VLM pattern can be adapted for other detection tasks
by swapping the prompt.  Examples:
  - Unleashed dogs: YOLO class 16 (dog) → VLM "Is this dog on a leash?"
  - Package delivery: YOLO class 0 (person) → VLM "Is this person carrying a parcel?"
Only the VlmClassifierConfig.prompt needs to change; everything else is reusable.

Authentication
--------------
Requires ANTHROPIC_API_KEY in the environment.  API access is SEPARATE from a
Claude.ai Pro subscription — it needs billing set up at console.anthropic.com.
  export ANTHROPIC_API_KEY="sk-ant-..."

Cost estimate
-------------
  claude-haiku-4-5-20251001  ≈ $0.001 per crop image (input + output tokens)
  A typical 2-year scan of Front Yard person-detections ≈ a few thousand crops
  → estimated total cost < $5

Usage
-----
  # Diagnostic: test on saved crop images (no full video scan)
  python police_vlm_detector.py --diagnostic

  # Scan specific date range  [NOT YET IMPLEMENTED — integrate with police_processor.py]
  python police_vlm_detector.py --start-date 2026-11-01 --end-date 2026-11-30
"""

from __future__ import annotations

import base64
import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional

import cv2
import numpy as np
from PIL import Image

try:
    import anthropic

    ANTHROPIC_AVAILABLE = True
except ImportError:
    ANTHROPIC_AVAILABLE = False

try:
    from ultralytics import YOLO as _UltralyticsYOLO

    YOLO_AVAILABLE = True
except ImportError:
    YOLO_AVAILABLE = False

from logging_config import create_logger

logger = create_logger(__name__)

# ---------------------------------------------------------------------------
# VLM prompt
# ---------------------------------------------------------------------------

_DEFAULT_OFFICER_PROMPT = (
    "You are analyzing a low-resolution security camera crop of a person or persons.\n"
    "Determine whether a uniformed police officer is clearly present.\n"
    "Look specifically for: dark navy/black structured uniform, badge on chest, "
    "gun holster/duty belt, radio/mic clip, police cap.\n"
    "Respond ONLY with valid JSON on a single line:\n"
    '{"is_officer": true or false, "confidence": 0.0 to 1.0, "cues": ["cue1", "cue2"]}\n'
    "Use is_officer=false when the evidence is ambiguous or the image is too blurry."
)

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------


@dataclass
class VlmClassifierConfig:
    """
    Reusable config for a YOLO→VLM two-stage classifier.

    To repurpose for a different detection task (e.g. unleashed dogs),
    swap yolo_classes, prompt, and event_label.
    """

    # Anthropic model to use — Haiku is fast and cheap; Sonnet for better accuracy
    model: str = "claude-haiku-4-5-20251001"

    # VLM prompt sent with each crop image
    prompt: str = _DEFAULT_OFFICER_PROMPT

    # Minimum VLM confidence to count as a positive detection
    confidence_threshold: float = 0.60

    # YOLO COCO class IDs to detect and crop (0 = person)
    yolo_classes: List[int] = field(default_factory=lambda: [0])

    # Minimum crop area (pixels²) — filters out distant specks
    min_bbox_area_px: int = 8000

    # Padding around bbox (fraction of bbox side)
    crop_padding: float = 0.05

    # Sample one frame every N frames  (stride=5 avoids missing short appearances)
    frame_stride: int = 5

    # YOLO model weights file
    yolo_model: str = "yolo11n.pt"

    # Human-readable label for log messages and output
    event_label: str = "police_officer"


# ---------------------------------------------------------------------------
# Result dataclass
# ---------------------------------------------------------------------------


@dataclass
class VlmDetection:
    """One VLM-confirmed detection in a video frame."""

    video_path: str
    device: str
    video_datetime: str
    frame_number: int
    event_label: str
    vlm_confidence: float
    cues: List[str]
    bbox_x1: int
    bbox_y1: int
    bbox_x2: int
    bbox_y2: int

    def to_dict(self) -> dict:
        return {
            "video_path": self.video_path,
            "device": self.device,
            "video_datetime": self.video_datetime,
            "frame_number": self.frame_number,
            "event_label": self.event_label,
            "vlm_confidence": round(self.vlm_confidence, 4),
            "cues": self.cues,
            "bbox_x1": self.bbox_x1,
            "bbox_y1": self.bbox_y1,
            "bbox_x2": self.bbox_x2,
            "bbox_y2": self.bbox_y2,
        }


# ---------------------------------------------------------------------------
# Detector
# ---------------------------------------------------------------------------


class VlmOfficerDetector:
    """
    Two-stage detector: YOLO finds person crops → Claude Haiku classifies each crop.

    Currently implements:
      - diagnostic() method: test on saved crop directories without video scanning
      - process_frame(): classify one BGR frame  [TODO: integrate into full scan]

    TODO (when resuming):
      - process_video(): scan one VideoMetadata, return List[VlmDetection]
      - integrate into police_processor.py as an optional second-pass on person crops
        (run after the CLIP car scan, only on videos where persons were detected)
    """

    def __init__(self, config: Optional[VlmClassifierConfig] = None):
        if not ANTHROPIC_AVAILABLE:
            raise ImportError(
                "anthropic package required: pip install anthropic"
            )
        if not YOLO_AVAILABLE:
            raise ImportError(
                "ultralytics required: pip install ultralytics"
            )

        self.config = config or VlmClassifierConfig()
        api_key = os.environ.get("ANTHROPIC_API_KEY")
        if not api_key:
            raise EnvironmentError(
                "ANTHROPIC_API_KEY not set.\n"
                "Export your API key: export ANTHROPIC_API_KEY='sk-ant-...'\n"
                "Create a key at: console.anthropic.com/settings/keys\n"
                "Note: requires billing at console.anthropic.com (separate from Claude.ai Pro)"
            )

        self._client = anthropic.Anthropic(api_key=api_key)
        logger.info(f"Loading YOLO: {self.config.yolo_model}")
        self._yolo = _UltralyticsYOLO(self.config.yolo_model)
        logger.info("VlmOfficerDetector ready.")

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _padded_crop(
        frame: np.ndarray, x1: int, y1: int, x2: int, y2: int, padding: float
    ) -> np.ndarray:
        h, w = frame.shape[:2]
        px = int(padding * max(x2 - x1, 1))
        py = int(padding * max(y2 - y1, 1))
        return frame[max(0, y1 - py):min(h, y2 + py), max(0, x1 - px):min(w, x2 + px)]

    @staticmethod
    def _encode_crop_b64(crop_bgr: np.ndarray) -> str:
        """Encode a BGR numpy crop to base64 JPEG string for the Anthropic API."""
        ok, buf = cv2.imencode(".jpg", crop_bgr, [cv2.IMWRITE_JPEG_QUALITY, 85])
        if not ok:
            raise ValueError("JPEG encoding failed")
        return base64.standard_b64encode(buf.tobytes()).decode()

    def _classify_crop(self, crop_bgr: np.ndarray) -> dict:
        """
        Send one crop to the VLM and return the parsed JSON response.

        Returns {"is_officer": bool, "confidence": float, "cues": list}
        Falls back to is_officer=False on parse errors.
        """
        b64 = self._encode_crop_b64(crop_bgr)
        msg = self._client.messages.create(
            model=self.config.model,
            max_tokens=128,
            messages=[
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "image",
                            "source": {
                                "type": "base64",
                                "media_type": "image/jpeg",
                                "data": b64,
                            },
                        },
                        {"type": "text", "text": self.config.prompt},
                    ],
                }
            ],
        )
        raw = msg.content[0].text.strip()
        try:
            result = json.loads(raw)
            return {
                "is_officer": bool(result.get("is_officer", False)),
                "confidence": float(result.get("confidence", 0.0)),
                "cues": result.get("cues", []),
            }
        except (json.JSONDecodeError, KeyError, ValueError):
            logger.warning(f"VLM response parse error: {raw!r}")
            return {"is_officer": False, "confidence": 0.0, "cues": []}

    # ------------------------------------------------------------------
    # Diagnostic: test on saved crop image files
    # ------------------------------------------------------------------

    def diagnostic(
        self,
        officer_crops_dir: str = "/tmp/officer_crops",
        quiet_crops_dir: str = "/tmp/quiet_crops",
    ) -> None:
        """
        Test the VLM on pre-saved crop images.

        Expects two directories of JPEG files:
          officer_crops_dir/  — crops from confirmed police events (expect is_officer=True)
          quiet_crops_dir/    — crops from quiet days (expect is_officer=False)

        These crops were saved during prior sessions; they are the reference images
        for validating VLM performance before committing to a full scan.

        Confirmed officer crops (Nov-10 2026 foot patrol, Front Yard 19:45-19:50):
          f0100_b3_score0.982.jpg  — two officers side by side (visually obvious)
          f0100_b1_score0.979.jpg  — single officer, side/back view, duty belt visible
          f0085_b0_score0.906.jpg  — person near foliage (CLIP FP, NOT an officer)
        """
        print("\n" + "=" * 70)
        print("VLM OFFICER DETECTION DIAGNOSTIC")
        print(f"  Model: {self.config.model}")
        print(f"  Confidence threshold: {self.config.confidence_threshold}")
        print("=" * 70)

        for label, dirpath, expect_positive in [
            ("OFFICER CROPS (expect is_officer=True)", officer_crops_dir, True),
            ("QUIET CROPS   (expect is_officer=False)", quiet_crops_dir, False),
        ]:
            print(f"\n  {label}")
            d = Path(dirpath)
            if not d.exists():
                print(f"    Directory not found: {dirpath}")
                continue

            jpegs = sorted(d.glob("*.jpg")) + sorted(d.glob("*.jpeg"))
            if not jpegs:
                print(f"    No JPEG files found in {dirpath}")
                continue

            for img_path in jpegs:
                bgr = cv2.imread(str(img_path))
                if bgr is None:
                    print(f"    Cannot read: {img_path.name}")
                    continue

                result = self._classify_crop(bgr)
                is_ok = result["is_officer"] == expect_positive
                status = "OK  " if is_ok else "FAIL"
                cues_str = ", ".join(result["cues"][:3]) if result["cues"] else "—"
                print(
                    f"    [{status}]  {img_path.name:<40}  "
                    f"officer={str(result['is_officer']):<5}  "
                    f"conf={result['confidence']:.2f}  "
                    f"cues: {cues_str}"
                )

        print("\n" + "=" * 70 + "\n")

    # ------------------------------------------------------------------
    # TODO: process_video — full video scan (not yet implemented)
    # ------------------------------------------------------------------

    # def process_video(self, video: VideoMetadata) -> List[VlmDetection]:
    #     """
    #     Scan one video: YOLO detect persons every frame_stride frames,
    #     VLM-classify each qualifying crop.
    #
    #     Returns list of VlmDetection for crops that exceed confidence_threshold.
    #
    #     Integration point with police_processor.py:
    #       - Run after the CLIP car-detection pass
    #       - Only on Front Yard + Balcony (the cameras with street access)
    #       - Cache results using the same PoliceActivityCache mechanism
    #     """
    #     raise NotImplementedError("TODO: implement when API access is confirmed")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def main() -> None:
    import argparse

    p = argparse.ArgumentParser(
        description="VLM-based police officer detection (YOLO → Claude Haiku)",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument(
        "--diagnostic",
        action="store_true",
        help="Test on saved crop images in /tmp/officer_crops and /tmp/quiet_crops",
    )
    p.add_argument(
        "--officer-crops",
        default="/tmp/officer_crops",
        metavar="DIR",
        help="Directory of JPEG crops from confirmed police events",
    )
    p.add_argument(
        "--quiet-crops",
        default="/tmp/quiet_crops",
        metavar="DIR",
        help="Directory of JPEG crops from quiet (non-police) days",
    )
    p.add_argument(
        "--model",
        default="claude-haiku-4-5-20251001",
        help="Anthropic model to use",
    )
    p.add_argument(
        "--threshold",
        type=float,
        default=0.60,
        help="Minimum VLM confidence to count as detection",
    )
    args = p.parse_args()

    if not ANTHROPIC_AVAILABLE:
        print("anthropic package not installed: pip install anthropic")
        return
    if not YOLO_AVAILABLE:
        print("ultralytics not installed: pip install ultralytics")
        return

    config = VlmClassifierConfig(
        model=args.model,
        confidence_threshold=args.threshold,
    )

    try:
        detector = VlmOfficerDetector(config)
    except EnvironmentError as e:
        print(f"Error: {e}")
        return

    if args.diagnostic:
        detector.diagnostic(
            officer_crops_dir=args.officer_crops,
            quiet_crops_dir=args.quiet_crops,
        )
    else:
        print("No action specified.  Use --diagnostic to test on saved crops.")
        print("Full video scan (--start-date / --end-date) is not yet implemented.")
        print("See TODO comment in process_video() for integration plan.")


if __name__ == "__main__":
    main()
