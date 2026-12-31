# Testing, demos and benchmarks

← Back to [README](../README.md)

There are three kinds of check:

1. **The pytest suite:** fast, needs no video data. Run it after every change.
2. **Standalone test scripts:** run against real clips or real caches. Most need the SSK drive mounted.
3. **`__main__` demos and benchmarks** inside the modules themselves.

---

## 1. pytest suite

```bash
source myenv/bin/activate
pytest                 # 26 tests, ~5 s
pytest -v test_activity.py
pytest test_config_devices.py::TestConfigDevices::test_basic_device_loading
```

There is no pytest config: pytest collects `test_*.py` in the repo folder. At exit, torch prints a few `--- Logging error --- … I/O operation on closed file` tracebacks. They are harmless.

| File | Tests | Covers | Needs |
|---|---|---|---|
| `test_config_devices.py` | 8 | Date-aware `devices.csv` mapping (swaps, open ranges) | nothing |
| `test_filename_parsing.py` | 1 | Eufy filename → serial, timestamp, device | nothing |
| `test_video_metadata_integration.py` | 1 | Date-aware device names in `VideoMetadata` | nothing |
| `test_activity.py` | 7 | Episodes, sequence model, `ActivityFilter`, story `activity:` block | nothing (synthetic) |
| `test_police_events.py` | 3 | Police incident clustering and tiers A/B/C | nothing (synthetic) |
| `test_audio_enhancer.py` | 4 | DeepFilterNet speech enhancement on generated audio (macOS `say` + noise) | ffmpeg, DeepFilterNet (README §2.5) |
| `test_optimization.py` | 1 | Creates YOLO detectors (`yolo11n.pt`) and checks MPS | torch, ultralytics |
| `test_integration.py` | 1 | Configuration options (logging only) | nothing |

---

## 2. Standalone test scripts (`python <file>`)

| Script | What it checks | Needs |
|---|---|---|
| `test_occupancy_filter.py` | A story with an `occupancy_status` filter, end to end | Archive CSVs in `record/`, writes to `stories/` |
| `test_occupancy_ml.py` | Train, save and load the occupancy model | Archive CSVs |
| `test_integration.py` (as a script) | Compares stories with optimized and standard detectors on real clips | SSK drive |
| `test_optimization.py` (as a script) | Optimized detector on the "2024-11-18 Backyard Planning" clips | SSK drive, GPU |
| `test_yolo11_vs_yolo26.py --size n --frames 30 [--task track] [--video PATH] [--num-videos 2]` | YOLO11 vs YOLO26 speed and detections; writes `yolo11_vs_yolo26_<size>_<task>_results.json` | Clips, `.pt` weights |
| `test_higher_resolution.py` | Person embeddings at 384 vs 224 px | `record/person_recognition/` data (currently missing) |
| `validate_integration.py` | Detector factory and config parsing with a fake path | nothing |
| `police_diagnose.py` | Police detector regression: quiet days must give 0 flags, police days at least 1 | SSK drive, GPU |
| `police_test_run.py` | Police detector on the 3 confirmed events; writes `stories/police/*` | SSK drive, GPU |

Recommended checks by area:

| After changing… | Run |
|---|---|
| Anything | `pytest` |
| `devices.csv`, filename parsing | `pytest test_config_devices.py test_filename_parsing.py test_video_metadata_integration.py` |
| `analysis_config.yaml` | `python video_analyzer.py --config analysis_config.yaml` with `process_stories: false` (loads everything, writes `videos.*`) |
| Stories, filters, video generation | A small story with `skip: false` and `video_generation: true` (for example `'2026-12-27 BW hitting Caveman piano'`) |
| Dashboards | `python dashboard.py`, then `python dashboard_interactive.py` |
| Occupancy | `python occupancy.py`, `python test_occupancy_ml.py`, `python test_occupancy_filter.py` |
| Cross-camera | `pytest test_activity.py`, then `python activity_analysis.py` |
| Police | `pytest test_police_events.py`, `python police_diagnose.py`, `python police_test_run.py` |
| Audio | `python test_audio_enhancer.py`, `python audio_enhancer.py` (atten_lim_db sweep) |
| Detection | `python validate_integration.py`, `python tag_visualizer.py` |

---

## 3. Demos inside modules (`python <module>.py`)

Each runs a hard-coded example. Inputs are on the SSK drive or the `record/` CSVs, and outputs go to `stories/`.

| Module | Demo |
|---|---|
| `video_generator.py` | Several highlight-video examples (trim, crop, 16:9, labels) |
| `audio_enhancer.py` | Sweep of `atten_lim_db` values; writes `<name>_atten<N>db.mp4` |
| `tag_visualizer.py` | Tags one clip with Yolo11x and renders `…_tags.mp4` |
| `tag_filtering.py` | Collapses and filters tracks from the 2024-11-18 tag files |
| `tag_processor.py` | Tag processing demo (expects `record/videos_in_batches.csv`, which no longer exists) |
| `video_metadata.py`, `video_filter.py` | Parse and filter examples |
| `dashboard.py`, `video_data_aggregator.py`, `video_graph_creator.py`, `video_scatter_plots_creator.py` | Graphs over the full database |
| `occupancy.py` | Occupancy tables plus model training |

---

## Benchmarks

| Script | Measures |
|---|---|
| `yolo_performance_benchmark.py` | YOLO speed on one hard-coded clip (`Batch010/T8600P1024260D5E_20241118084615.mp4`), MPS/CPU. Results in `yolo_benchmark_results.json` |
| `performance_benchmarks.py --video PATH [--frames 50] [--compare] [--optimize-batch] [--test-models] [--models a.pt,b.pt] [--output f.json]` | Optimized vs standard detector, batch-size tuning |
| `video_parsing_performance_comparison.py [--config analysis_config.yaml] [--num_files 100]` | Metadata parsing methods (ffprobe vs others) |
| `analysis_config_detector_comparison.yaml` | `python video_analyzer.py --config analysis_config_detector_comparison.yaml`: Yolo11x vs Yolo11x_Optimized on one Batch022 clip. The first run scans Batch022 into `record/demo_Batch022.csv` |
| `parameter_tuning_system.py`, `simple_resolution_test.py`, `crop_resolution_comparison.py` | Person-recognition tuning (need person-recognition data) |
