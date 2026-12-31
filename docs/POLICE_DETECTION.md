# Police Detection System

← Back to [README](../README.md) · Related: [OBJECT_DETECTION.md](OBJECT_DETECTION.md), [CROSS_CAMERA_ACTIVITY.md](CROSS_CAMERA_ACTIVITY.md)

Documentation for the YOLO + CLIP police activity detector built over Nov–Dec 2026.

---

## Overview

Scans the Eufy security camera archive for police presence using a two-stage pipeline:

1. **YOLO** (yolo11n.pt) detects cars, trucks, buses, and persons in each frame.
2. **CLIP** (ViT-B/32) zero-shot classifies each detected crop against police-specific text prompts.

Results are stored in a persistent per-video WAL cache (`police_activity_cache.csv`).  
Scans can be interrupted and resumed at any point.

**Current capability**: detects police *vehicles* reliably.  
**Known gap**: foot patrols with no vehicles are missed (see [Officer Detection](#officer-detection) below).

---

## Confirmed Events

| Date | Type | Cameras | Detected? |
|---|---|---|---|
| 2026-08-19 | Cars + officers | Back Gate, Garage, Front Yard (07:22–10:00) | **Yes** — 3 cameras |
| 2026-11-10 | Officers on foot only | Front Yard (19:45–19:50) | **No** — car-only detector |
| 2026-11-22 | Police cars | Garage, Front Yard (20:43–20:56) | **Yes** — 2 cameras |

---

## Module Reference

### Core pipeline

| File | Role |
|---|---|
| `police_activity_cache.py` | WAL-based per-video cache (CSV). Append-only writes; last row per file wins. Module-level singleton used by `VideoSelector` for `police_activity` filter. |
| `police_detector.py` | `PoliceDetector` + `PoliceDetectorConfig`. Two entry points: `process_video_with_tags()` (fast, uses pre-computed YOLO tags) and `process_video_direct()` (inline YOLO + CLIP, works without tags). |
| `police_processor.py` | **Main CLI.** Incremental scan over a date range, recalibration, playlist export. See commands below. |
| `police_events.py` | Multi-camera correlation: clusters cached flags into incidents, keeps those with ≥N cameras and tiers them A/B/C (see [Incident tiers](#incident-tiers)). Two modes: time-window (`--window`) and day-level (`--by-day`). |

### Diagnostics and testing

| File | Role |
|---|---|
| `police_diagnose.py` | Regression test: runs the pipeline on quiet days (expect 0 flags) and confirmed police days (expect ≥1 flag). Quick sanity check after threshold changes. |
| `police_officer_diagnose.py` | CLIP prompt-variant diagnostic for officer detection. Tested 6 prompt variants at stride=5; conclusion: CLIP cannot separate officers from dark-clothed civilians at any threshold. See [Officer Detection](#officer-detection). |
| `police_test_run.py` | Per-story detailed test on the 3 confirmed events. Saves per-story CSV, JSON, and M3U outputs. |
| `police_vlm_detector.py` | **VLM skeleton** — Claude Haiku-based officer classifier. Diagnostic mode works; full video scan not yet implemented. See [Officer Detection](#officer-detection). |

### Deprecated (do not use)

| File | Replacement |
|---|---|
| `police_search.py` | `police_processor.py` — predates the cache, doesn't resume |
| `police_make_playlists.py` | `police_processor.py --playlist PATH` |

---

## Current Thresholds

Configured via `PoliceDetectorConfig` defaults + per-device overrides applied with `--recalibrate`:

| Device | Car threshold | Officer threshold | Notes |
|---|---|---|---|
| Front Yard | 0.60 | disabled (1.0) | Main street-facing camera |
| Garage | 0.60 | disabled (1.0) | |
| Back Gate | 0.60 | disabled (1.0) | |
| Balcony | 0.80 | disabled (1.0) | Raised after FP review |
| Corner Junction | 0.98 | disabled (1.0) | Very high — every car through intersection triggered; still ~52 flags |

Officer detection is globally disabled (`threshold=1.0`) because CLIP cannot distinguish
uniformed officers from dark-clothed civilians at any usable threshold.

---

## Common Commands

```bash
# Check cache status (processed counts + flagged days)
python police_processor.py --show-status

# Resume any unprocessed videos (all 5 cameras, all dates)
caffeinate -i python police_processor.py --start-date 2024-01-01

# Process a specific date range
python police_processor.py --start-date 2026-11-01 --end-date 2026-11-30

# Retroactively raise a device's threshold (demotes low-confidence flags without re-scanning)
python police_processor.py --recalibrate 'Corner Junction' 0.98 --recalibrate Balcony 0.80

# Compact the cache (remove duplicate WAL rows)
python police_processor.py --compact

# Generate a playlist of all flagged videos (write under ~/Movies, never ~/Desktop or ~/Documents: OneDrive)
python police_processor.py --playlist ~/Movies/EufySecurityVideos/stories/police/police_all.m3u

# Multi-camera correlation — time-window view
python police_events.py --window 30 --min-devices 2

# Multi-camera correlation — day-level view (more robust for sparse events)
python police_events.py --by-day --min-devices 2

# Include daytime front-only incidents (tier C, hidden by default), for a date range, as a playlist
python police_events.py --min-tier C --start-date 2026-12-01 --playlist ~/Movies/EufySecurityVideos/stories/police/dec.m3u

# Run regression test on confirmed events
python police_test_run.py

# Run pipeline on quiet days + police days (quick sanity check)
python police_diagnose.py
```

---

## Incident tiers

Since the Balcony re-aim (2026-11-09), Balcony sees the street. Passing vehicles therefore produce daytime Balcony + Front Yard flag clusters, and most of those are not visits. Real visits almost always reach the Garage or Back Gate cameras (driveway, service road). `police_events.py` assigns each incident a tier:

| Tier | Rule | Meaning |
|---|---|---|
| A | Includes an anchor camera (`--anchor-devices`, default Garage and Back Gate) | Probable visit |
| B | Front cameras only, starting at night (`--night`, default 16:30–07:00) | Possible visit |
| C | Front cameras only, daytime | Mostly street traffic |

The default `--min-tier B` shows tiers A and B. Use `--min-tier C` when looking for a daytime visit to the front (for example 2026-12-02 09:32). Other flags: `--window` (minutes, default 30), `--min-devices` (default 2), `--start-date`, `--end-date`, `--by-day`, `--playlist PATH`, `--cache`.

`test_police_events.py` covers the tiers and the clustering with synthetic data.

---

## Using police flags in stories

Any story selector can filter on the cache:

```yaml
  - name: '2026 police-flagged clips, Garage'
    selectors:
      - date_regex: "2026-.*"
        devices: ['Garage']
        police_activity: true     # false = only clips that were scanned and not flagged
```

Clips that have not been scanned yet are excluded whenever `police_activity` is set. Run `police_processor.py` first.

---

## Monthly routine

```bash
caffeinate -i python police_processor.py --start-date 2026-12-01   # scan the new clips (resumable)
python police_processor.py --show-status
python police_events.py --start-date 2026-12-01                     # review A/B incidents
```

Record new confirmed visits in the [Confirmed Events](#confirmed-events) table: they are the regression ground truth.

---

## Officer Detection

### Why CLIP fails

CLIP (ViT-B/32) maps "dark structured uniform with equipment" and "dark casual
hoodie with backpack" to nearly identical image embeddings at the resolution of
typical security camera crops.  Confirmed officers score 0.982, confirmed civilians
score 0.994 — the distributions fully overlap.  No prompt engineering fixes this;
it is a fundamental resolution/training limitation.

Detailed results in `police_officer_diagnose.py` (6 prompt variants, stride=5,
confirmed Nov-10 2026 foot-patrol crops).

### VLM approach (ready to resume)

`police_vlm_detector.py` implements a skeleton for a Claude Haiku-based classifier:

- YOLO detects person crops (same as current pipeline)
- Each crop is sent as a base64 JPEG to Claude Haiku with a structured prompt
- Haiku returns `{"is_officer": bool, "confidence": float, "cues": [...]}`
- Estimated cost: ~$0.001/crop; a full Front Yard scan ≈ <$5 total

**To resume:**

1. Ensure API access: `export ANTHROPIC_API_KEY="sk-ant-..."` (key from console.anthropic.com/settings/keys; billing separate from Claude.ai Pro)
2. Run the diagnostic to validate before committing to a full scan:
   ```bash
   python police_vlm_detector.py --diagnostic
   ```
   The diagnostic reads reference crops from `/tmp/officer_crops/` (confirmed officers) and `/tmp/quiet_crops/` (civilians), and the paths can be overridden with flags. **These folders are gone** because `/tmp` is cleared on reboot. Re-extract person crops from the confirmed events (for example 2026-11-10 19:45–19:50, Front Yard) and from a quiet day, and store them somewhere durable such as `~/Movies/EufySecurityVideos/record/police_reference_crops/`.
3. If diagnostic results are good, implement `process_video()` in `police_vlm_detector.py` following the TODO comment, then integrate into `police_processor.py`.

### Generalising to other detection tasks

The VLM approach in `police_vlm_detector.py` uses a generic `VlmClassifierConfig` dataclass.
To detect something else (e.g., unleashed dogs from neighbors):

```python
from police_vlm_detector import VlmClassifierConfig, VlmOfficerDetector

config = VlmClassifierConfig(
    yolo_classes=[16],           # COCO class 16 = dog
    prompt=(
        "You are analyzing a security camera frame crop containing a dog.\n"
        "Determine whether the dog is on a leash held by a person.\n"
        "Respond ONLY with valid JSON: "
        '{"on_leash": true or false, "confidence": 0.0 to 1.0, "cues": [...]}'
    ),
    event_label="unleashed_dog",
    min_bbox_area_px=4000,       # dogs can be smaller than persons
    frame_stride=10,
)
detector = VlmOfficerDetector(config)
```

The YOLO detection, crop extraction, base64 encoding, and API call chain are
identical; only the classes, prompt, and label change.

---

## Cache File Location

```
/Users/GZ5MCM/Movies/EufySecurityVideos/record/police_activity_cache.csv
```

The path is hard-coded in `police_activity_cache.py` (`DEFAULT_CACHE_PATH`); override it with `--cache`. Rebuilding the cache takes many hours of scanning, so back it up (see [DATA_MANAGEMENT.md](DATA_MANAGEMENT.md#backing-up-the-local-data)). The numbered `police_activity_cache.csv N.csv` files next to it are old snapshots, and nothing reads them.

Schema: `filename, device, video_datetime, is_police, best_confidence, event_types, processed_at`

As of 2026-12-01: ~122,000 videos processed (99.9%), ~2,850 flagged (2.3%).
