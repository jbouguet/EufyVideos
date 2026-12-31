# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

Python library for managing, analyzing, and processing home security video collections from Eufy cameras. Covers video metadata management, YOLO-based object detection/tracking, person recognition (CLIP + ReID embeddings), occupancy detection, interactive dashboards, and composite video generation.

## Documentation

The full documentation starts at `README.md` (setup from scratch, routine operations, documentation map) and continues in `docs/`:
`DATA_MANAGEMENT.md` (storage, backup → Batch → archive, devices.csv, occupancy), `STORIES.md` (config and story language, video generation, dashboards), `OBJECT_DETECTION.md`, `CROSS_CAMERA_ACTIVITY.md`, `POLICE_DETECTION.md`, `PERSON_RECOGNITION.md`, `TESTING.md` and `ROADMAP.md` (status, known issues, ideas).
Keep these up to date when behavior changes, and keep their cross-links working.

## Setup & Environment

- **Python 3.12** recommended (3.13 also supported; 3.11 and below not supported)
- **ffmpeg** required: `brew install ffmpeg`
- **Plotly 5.24.1** strictly required (6.x breaks graph orientations)
- Virtual env `myenv` in the repo: `/opt/homebrew/bin/python3.12 -m venv myenv && source myenv/bin/activate && pip install -r requirements.txt`
- Optional DeepFilterNet (audio enhancement) is installed separately with `--no-deps`; see README §2.5. Never add it back to `requirements.txt` (its numpy<2 pin downgrades numpy).
- Verify: `python -c "from version_config import verify_environment; verify_environment(raise_on_error=True)"`

## Storage constraints (this laptop)

- Repo, local data and outputs live under `~/Movies/EufySecurityVideos/{python/EufyVideos,record,stories}`. Never write to `~/Documents` or `~/Desktop` (OneDrive-synced).
- Raw clips are on `/Volumes/SSK Drive/record/BatchNNN` (backup copy on `/Volumes/Eufy Videos`). Corporate DLP blocks scripted file creation on USB drives ("Operation not permitted"). Code must not write to `/Volumes/...`, and the user copies files there with Finder.

## Running Tests

```bash
# All tests (26, no video data needed; torch "Logging error" noise at exit is harmless)
pytest

# Single test file
pytest test_config_devices.py

# Single test function
pytest test_config_devices.py::TestConfigDevices::test_basic_device_loading

# Verbose
pytest -v
```

## Main Entry Points

All scripts run from the `EufyVideos/` directory:

```bash
# Main analysis pipeline (primary entry point)
python video_analyzer.py --config analysis_config.yaml [--debug]

# Interactive web dashboard (Dash on localhost:8050)
python dashboard_interactive.py

# Static dashboard graphs
python dashboard.py

# Occupancy model training/inference
python occupancy.py

# Cross-camera activity report
python activity_analysis.py

# Police scan status / incidents
python police_processor.py --show-status
python police_events.py

# Tag visualization (annotated video output)
python tag_visualizer.py
```

## Architecture

### Configuration System
- **`config.py`**: Singleton `Config` class. Loads device serial-to-name mappings from `devices.csv`. Supports date-ranged device assignments (same serial can map to different device names over time). Also defines file naming conventions (METADATA, PLAYLIST, GRAPHS, etc.).
- **`analysis_config.yaml`**: Primary pipeline config. Uses custom YAML loader (`JoinPathsLoader` in `video_analyzer.py`) with `!join` tag for path composition and YAML anchors/aliases for DRY paths.
- **`devices.csv`**: CSV with columns `Serial,Device,start_date,end_date`. Date ranges allow reassigning physical cameras to different logical locations.

### Data Flow Pipeline

```
analysis_config.yaml
  → VideoAnalyzer loads VideoDatabaseList (multiple video sources)
    → VideoDatabase loads VideoMetadata from directories or cached CSV files
      → VideoFilter/VideoSelector applies date/time/device/duration filters
        → Story objects process filtered videos:
            ├─ Dashboard/InteractiveDashboard (visualization)
            ├─ TagProcessor → ObjectDetector (detection/tracking)
            ├─ VideoGenerator (composite video creation)
            └─ Occupancy (occupancy status detection)
```

### Key Module Groups

**Video Management**: `video_metadata.py` (core `VideoMetadata` dataclass), `video_database.py` (`VideoDatabase`/`VideoDatabaseList`), `video_filter.py` (`VideoFilter`, `VideoSelector`, `DateRange`, `TimeRange`)

**Detection/Tracking**: `object_detector_base.py` (abstract `ObjectDetector` + `ObjectDetectorFactory`), `object_detector_yolo.py`, `object_detector_yolo_optimized.py`, `object_detector_florence2.py`. Factory creates detectors from `TaggerConfig`. `tag_processor.py` orchestrates detection and produces `VideoTags` (JSON-serializable).

**Person Recognition**: `person_detector.py` (`PersonCrop`, `PersonTrack`) → `person_embedding.py` (CLIP + ReID embeddings) → `person_clustering.py` / `conservative_person_clustering.py` (DBSCAN/agglomerative clustering with quality metrics)

**Visualization**: `video_data_aggregator.py` (temporal aggregation into daily/hourly DataFrames), `video_graph_creator.py` / `video_scatter_plots_creator.py` (Plotly graphs), `dashboard.py` (static HTML), `dashboard_interactive.py` (Dash web app)

**Video Generation**: `video_generator.py` (`VideoGenerator` with `InputFragments`/`OutputVideo` configs for trimming, cropping, scaling, timestamp overlay), `story_creator.py` (`Story` class orchestrating the full workflow from YAML config), `audio_enhancer.py` (`AudioEnhancer` — optional DeepFilterNet-based post-process that takes a `VideoGenerator` output mp4 and produces a copy with the audio track denoised/voice-isolated; video stream is untouched)

**Occupancy**: `occupancy.py` — three modes: `CALENDAR` (manual), `HEURISTIC` (activity thresholds), `ML_MODEL` (Decision Tree trained on daily activity features, saved as `occupancy_model.pkl`)

**Cross-camera activity**: `camera_topology.py` (declared cameras/edges/changes, `ACTIVITY_TYPES`), `activity_analysis.py` (co-trigger coupling, false-positive streaks, episodes, HTML report from `stories/videos.csv`), `activity_model.py` (`ActivitySequenceModel` episode reliability), `activity_filter.py` (story `activity:` filter)

**Police detection**: `police_processor.py` (scan CLI) → `police_detector.py` (YOLO + CLIP) → `police_activity_cache.py` (per-clip WAL cache, used by the `police_activity` selector) → `police_events.py` (multi-camera incidents, tiers A/B/C). `police_vlm_detector.py` is a VLM skeleton for officers on foot

### Design Patterns
- **Singleton**: `Config` class
- **Factory**: `ObjectDetectorFactory.create_detector()` — register new detectors here
- **Dataclass-heavy**: `VideoMetadata`, `InputFragments`, `OutputVideo`, `TaggerConfig`, `Story`, etc.
- **Custom YAML**: `!join` tag for path composition via `JoinPathsLoader`
- **Centralized logging**: `logging_config.py` → `create_logger(__name__)`

## Code Style

- Formatter: **black**
- Type checking: **mypy**
- Linting: **pylint**
