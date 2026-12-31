# Object detection and tracking ("tags")

← Back to [README](../README.md)

Stories can run an object detector over their clips and save the results as a **tag file**: per clip, per sampled frame, a list of boxes with a class, a confidence and, in `Track` mode, a persistent `track_id`. Tag files can be reloaded at startup and attached to the database, so other stories reuse them without running detection again. Tags also feed the police detector ([POLICE_DETECTION.md](POLICE_DETECTION.md)) and the person-recognition pipeline ([PERSON_RECOGNITION.md](PERSON_RECOGNITION.md)).

---

## Running detection from a story

```yaml
  - name: '2024-11-18 - Backyard Planning'
    selectors:
      - date_regex: "2024-11-18"
        devices: ['Backyard']
    tag_processing: true
    tag_processing_config:
      model: "Yolo11x"          # see the model list below
      task: "Track"             # "Detect" (per frame) or "Track" (adds track_id)
      num_frames_per_second: 1  # sampling rate for detection, not playback
      conf_threshold: 0.2
      batch_size: 8             # used by *_Optimized models
      enable_gpu: true          # MPS on Apple silicon
    tag_video_generation: true  # also render <name>_tags.mp4 with boxes and trails
    tag_video_generation_config:
      output_size: {width: 1600, height: 900}
      use_color_from_track_id: true
```

Output: `stories/<name>_<model>_<task>_<fps>fps_tags.json`. If `tag_processing: false` and that file already exists, it is loaded instead.

To make tags available to **every** story, move the file to `/Volumes/SSK Drive/record/tags_database/` (with Finder) and list it in `tag_database_files`:

```yaml
tag_database_files:
- !join [*tags_dir, "/2024-11-18 - Backyard Planning_Yolo11x_Track_1.5fps_tags.json"]
```

When several files are loaded, they are merged and deduplicated (boxes with IoU ≥ 0.8 are treated as duplicates).

### Models (`ObjectDetectorFactory` in `object_detector_base.py`)

| `model` value | Implementation |
|---|---|
| `Yolo11n/s/m/l/x`, `Yolo26n/s/m/l/x`, `Yolo10n/s/m/l/x` | `object_detector_yolo.py` (Ultralytics), one frame at a time |
| any of the above + `_Optimized` (for example `Yolo11x_Optimized`) | `object_detector_yolo_optimized.py`: batched GPU inference |
| `Florence-2` | `object_detector_florence2.py` (`microsoft/Florence-2-large`), restricted to common outdoor classes. `python florence-2_model_loader.py` pre-downloads the model |

TensorFlow detection (`object_detector_tensorflow.py`) is deprecated and not registered. The `yolo11*.pt` and `yolo26*.pt` weights are in the repo. Ultralytics names YOLOv10 weights `yolov10*.pt`, so check `Yolo10*` before relying on it.

To add a detector, subclass `ObjectDetector` and register it in `ObjectDetectorFactory.create_detector()`.

---

## Choosing the sampling rate

`tags_database/` on the SSK drive holds a series of experiments on the same clips at 0.15–15 fps (`..._Yolo11x_Track_<fps>fps_tags.json`). The stories that produced them sit between the `TAGS DATABASE - START/END` markers in `analysis_config.yaml`. They are commented out in `tag_database_files` and can be re-enabled for comparison.

---

## Working with tags in Python

| Module | Use |
|---|---|
| `tag_processor.py` | `TaggerConfig`, `TagProcessor.run(videos) → VideoTags`. `VideoTags.to_file/from_file/merge/to_videos` |
| `tag_filtering.py` | `filter_by_values` (by class or confidence), `tags_to_tracks`, `tracks_to_tags` (collapse or reshape tracks) |
| `tag_visualizer.py` | `TagVisualizer.run(videos, out.mp4)`: draws boxes and track trails. `python tag_visualizer.py` runs a one-clip demo |
| `coco_classes.txt` | Class names used by YOLO |

---

## Benchmarks and comparisons

See [TESTING.md](TESTING.md#benchmarks) for `yolo_performance_benchmark.py`, `performance_benchmarks.py`, `test_yolo11_vs_yolo26.py`, `test_optimization.py` and `analysis_config_detector_comparison.yaml`. The last one compares `Yolo11x` with `Yolo11x_Optimized` on one clip, to check bounding-box lag. `example_optimized_config.yaml` is a snippet of optimized-detector stories to paste into the main config.

Saved results: `yolo_benchmark_results.json`.

---

## Status

- Detection and tracking: working. Used for the fps experiments, the police detector and person crops.
- Tags are **not** run on the whole archive. They are produced per story, on demand.
- Combining tags with cross-camera episodes, for example "person detected on every camera of a `street -> front door` episode", is a planned next step ([ROADMAP.md](ROADMAP.md)).
