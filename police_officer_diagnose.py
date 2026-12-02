#!/usr/bin/env python3
"""
Officer Detection Diagnostic

Tests multiple CLIP prompt variants on the confirmed Nov 10, 2026 foot-patrol
videos (Front Yard 19:45–19:50) vs. quiet-day baseline clips.

For each person crop detected by YOLO, reports the CLIP score under every
prompt variant side-by-side so we can find prompts that:
  - Score HIGH on real police officers (recall)
  - Score LOW on civilians (precision)

Additionally tests a torso-crop variant (top half of person bbox) since
the badge and duty belt are on the torso, not the full body.

Usage:
    python police_officer_diagnose.py
    python police_officer_diagnose.py --quiet-only    # only run baseline
    python police_officer_diagnose.py --police-only   # only run police cases
"""

import argparse

import cv2
import numpy as np
from PIL import Image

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

from video_analyzer import AnalysisConfig, VideoAnalyzer
from video_filter import DateRange, TimeRange, VideoFilter, VideoSelector

# ---------------------------------------------------------------------------
# Prompt variants to test
# (each variant: 2 positive + 2 negative = 0.50 neutral baseline)
# ---------------------------------------------------------------------------

VARIANTS = {
    "current": {
        "pos": [
            "a police officer in a dark blue uniform with badge, gun belt, and equipment",
            "a law enforcement officer in full duty uniform",
        ],
        "neg": [
            "a person in casual street clothes with no uniform or equipment",
            "a delivery driver or worker in ordinary work clothing",
        ],
    },
    "equipment": {
        "pos": [
            "a person wearing a police badge and duty belt with a gun holster",
            "a police officer with equipment belt, badge on chest, and radio",
        ],
        "neg": [
            "a person in casual dark clothing like a hoodie or jeans",
            "a person with no visible badge, holster, or law enforcement equipment",
        ],
    },
    "structural": {
        "pos": [
            "a police officer in a formal structured uniform with epaulettes and badge",
            "a law enforcement officer with a duty belt, holster, and radio on their waist",
        ],
        "neg": [
            "a person wearing loose casual clothes like a t-shirt or hoodie",
            "a civilian pedestrian in everyday street clothing without equipment",
        ],
    },
    "specific": {
        "pos": [
            "a police officer wearing a badge, gun holster, handcuffs, and radio",
            "a uniformed police officer with a full tactical duty belt on their waist",
        ],
        "neg": [
            "a civilian pedestrian in everyday street clothes",
            "a person in dark casual clothes walking on the street",
        ],
    },
    "simple": {
        "pos": [
            "a police officer",
            "a uniformed law enforcement officer",
        ],
        "neg": [
            "a civilian person",
            "an ordinary pedestrian in casual clothes",
        ],
    },
    "torso_equipment": {
        # Designed for torso crops (top half of person bbox)
        "pos": [
            "a police uniform shirt with a badge and shoulder epaulettes",
            "a law enforcement officer's chest with a badge and radio mic",
        ],
        "neg": [
            "a person wearing a t-shirt, hoodie, or casual jacket",
            "a person in a dark casual top without any badge or insignia",
        ],
    },
}

# ---------------------------------------------------------------------------
# Test cases
# ---------------------------------------------------------------------------

TESTS = [
    # --- Known police foot patrol (expect HIGH scores) ---
    {
        "label":  "POLICE  Nov-10 Front Yard 19:45",
        "expect": "police",
        "device": "Front Yard",
        "date":   "2026-11-10",
        "t_start": "19:45:00",
        "t_end":   "19:50:00",
    },
    # --- Quiet baselines (expect LOW scores) ---
    {
        "label":  "QUIET   Oct-01 Front Yard",
        "expect": "quiet",
        "device": "Front Yard",
        "date":   "2026-10-01",
        "t_start": "12:00:00",
        "t_end":   "12:30:00",
    },
    {
        "label":  "QUIET   Oct-01 Front Yard (eve)",
        "expect": "quiet",
        "device": "Front Yard",
        "date":   "2026-10-01",
        "t_start": "18:00:00",
        "t_end":   "18:30:00",
    },
    {
        "label":  "QUIET   Nov-07 Front Yard",
        "expect": "quiet",
        "device": "Front Yard",
        "date":   "2026-11-07",
        "t_start": "19:00:00",
        "t_end":   "20:00:00",
    },
]

MAX_VIDEOS = 4
MIN_PERSON_AREA = 8000   # slightly lower than main pipeline to catch more crops
YOLO_PERSON_CLS = {0}
CROP_PADDING = 0.05


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def padded_crop(frame: np.ndarray, x1: int, y1: int, x2: int, y2: int,
                padding: float = CROP_PADDING) -> Image.Image:
    h, w = frame.shape[:2]
    px = int(padding * max(x2 - x1, 1))
    py = int(padding * max(y2 - y1, 1))
    cx1 = max(0, x1 - px)
    cy1 = max(0, y1 - py)
    cx2 = min(w, x2 + px)
    cy2 = min(h, y2 + py)
    crop = frame[cy1:cy2, cx1:cx2]
    if crop.size == 0:
        crop = frame
    return Image.fromarray(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))


def torso_crop(frame: np.ndarray, x1: int, y1: int, x2: int, y2: int) -> Image.Image:
    """Crop to the top 55% of a person bbox (torso/chest area)."""
    height = y2 - y1
    torso_y2 = y1 + int(0.55 * height)
    return padded_crop(frame, x1, y1, x2, torso_y2, padding=0.05)


def encode_prompts(model, device, pos, neg):
    tokens = clip.tokenize(pos + neg).to(device)
    with torch.no_grad():
        features = model.encode_text(tokens)
        features = features / features.norm(dim=-1, keepdim=True)
    return features, len(pos)


def classify(model, preprocess, device, image: Image.Image, features, n_pos: int) -> float:
    img_tensor = preprocess(image).unsqueeze(0).to(device)
    with torch.no_grad():
        img_feat = model.encode_image(img_tensor)
        img_feat = img_feat / img_feat.norm(dim=-1, keepdim=True)
        probs = (100.0 * img_feat @ features.T).softmax(dim=-1)
        return probs[0, :n_pos].sum().item()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser(description="Officer prompt variant diagnostic")
    parser.add_argument("--quiet-only", action="store_true")
    parser.add_argument("--police-only", action="store_true")
    parser.add_argument("--config", default="analysis_config.yaml")
    args = parser.parse_args()

    if not CLIP_AVAILABLE:
        print("CLIP not available. Install: pip install git+https://github.com/openai/CLIP.git")
        return
    if not YOLO_AVAILABLE:
        print("YOLO not available. Install: pip install ultralytics")
        return

    # Load models
    print("Loading CLIP …")
    torch_device = (
        "mps" if torch.backends.mps.is_available()
        else ("cuda" if torch.cuda.is_available() else "cpu")
    )
    clip_model, preprocess = clip.load("ViT-B/32", device=torch_device)
    clip_model.eval()

    # Pre-encode all variants
    variant_features = {}
    for name, prompts in VARIANTS.items():
        feats, n_pos = encode_prompts(clip_model, torch_device, prompts["pos"], prompts["neg"])
        variant_features[name] = (feats, n_pos)
    print(f"  {len(VARIANTS)} variants encoded.")

    print("Loading YOLO …")
    yolo = _UltralyticsYOLO("yolo11n.pt")
    print("  YOLO ready.")

    print("Loading video database …")
    cfg = AnalysisConfig.from_file(args.config)
    all_videos = VideoAnalyzer.load_videos_database(cfg.video_database_list)

    variant_names = list(VARIANTS.keys())
    header = f"{'Test':<40}  {'Crops':>5}  " + "  ".join(f"{n:>10}" for n in variant_names)
    print(f"\n{'-'*len(header)}")
    print(header)
    print(f"  {'(expect)':38}  {'':>5}  " + "  ".join(f"{'pos/neg':>10}" for _ in variant_names))
    print(f"{'-'*len(header)}")

    for test in TESTS:
        if args.quiet_only and test["expect"] != "quiet":
            continue
        if args.police_only and test["expect"] != "police":
            continue

        sel = VideoSelector(
            devices=[test["device"]],
            date_range=DateRange(start=test["date"], end=test["date"]),
            time_range=TimeRange(start=test["t_start"], end=test["t_end"]),
        )
        videos = VideoFilter.by_selectors(all_videos, [sel])[:MAX_VIDEOS]

        # Accumulate scores across all person crops in all videos
        all_scores = {name: [] for name in variant_names}
        total_crops = 0

        for video in videos:
            cap = cv2.VideoCapture(video.full_path)
            if not cap.isOpened():
                continue
            frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

            for frame_num in range(0, frame_count, 30):
                cap.set(cv2.CAP_PROP_POS_FRAMES, frame_num)
                ret, frame = cap.read()
                if not ret:
                    continue

                results = yolo(frame, classes=[0], verbose=False)
                for box in results[0].boxes:
                    x1, y1, x2, y2 = (int(v.item()) for v in box.xyxy[0])
                    if (x2 - x1) * (y2 - y1) < MIN_PERSON_AREA:
                        continue
                    total_crops += 1

                    full_crop = padded_crop(frame, x1, y1, x2, y2)
                    t_crop = torso_crop(frame, x1, y1, x2, y2)

                    for name in variant_names:
                        feats, n_pos = variant_features[name]
                        # Use torso crop for torso_equipment variant, full crop for others
                        img = t_crop if name == "torso_equipment" else full_crop
                        score = classify(clip_model, preprocess, torch_device, img, feats, n_pos)
                        all_scores[name].append(score)

            cap.release()

        if not any(all_scores[n] for n in variant_names):
            scores_str = "  ".join(f"{'no crops':>10}" for _ in variant_names)
            print(f"  {test['label']:<40}  {0:>5}  {scores_str}")
            continue

        # Report max score per variant (we care about whether the best crop gets detected)
        scores_str = "  ".join(
            f"{max(all_scores[n]):.3f} ({len(all_scores[n]):2})" if all_scores[n] else f"{'—':>10}"
            for n in variant_names
        )
        print(f"  {test['label']:<40}  {total_crops:>5}  {scores_str}")

    print(f"{'-'*len(header)}")
    print()
    print("Scores shown as: max_score (n_crops)")
    print("Baseline (random guess) = 0.500  |  Goal: police >0.65, quiet <0.60")


if __name__ == "__main__":
    main()
