# Person recognition (experimental)

← Back to [README](../README.md) · Related: [OBJECT_DETECTION.md](OBJECT_DETECTION.md), [TRACK_CLUSTERING_ANALYSIS.md](TRACK_CLUSTERING_ANALYSIS.md), [ROADMAP.md](ROADMAP.md)

The goal is to recognize recurring people (family, friends, regular visitors) across clips and cameras. The pipeline was built and run in mid-2025 on a small sample of 7 clips and about 1,400 person crops. It is **not** part of the story pipeline yet: each stage is a separate script.

```
clip ─► YOLO person tracks ─► crops (224×224) ─► CLIP + ReID embeddings (512-d)
     ─► conservative clustering ─► visual inspection ─► manual labels / mega-clusters
     ─► Siamese refinement model ─► auto-labeling of new crops
```

---

## Current status (Dec 2026)

| Stage | Status |
|---|---|
| Person detection and crops (`person_detector.py`) | Works through the Python API. There is no CLI |
| Embeddings (`person_embedding.py`) | Works through the Python API. There is no CLI |
| Clustering, inspection, labeling, Siamese model | Scripts exist and run on saved embeddings |
| Integration into stories (`enable_person_recognition`) | **Not implemented.** `TagProcessor` reads the setting and only logs "not yet integrated" |
| Streamlit labeling GUI | Removed in the June 2025 cleanup (commit `575480a`). `cluster_labeling_tool.py` is the command-line replacement. The orphaned launcher and test were removed in Dec 2026 |
| **Data** | `record/person_recognition/` (crops, embeddings, clusters, labels, model) and `person_recognition_tags.json` are **not present** on the laptop or on either drive. They were probably lost in an earlier move, so they must be regenerated |

---

## Components

| File | Purpose |
|---|---|
| `person_detector.py` | `PersonDetector`, `PersonTrack`, `PersonCrop`. Runs YOLO tracking (default `Yolo11x_Optimized`), groups detections into person tracks, and extracts and resizes crops (up to N per track) |
| `person_embedding.py` | `PersonEmbeddingGenerator`. CLIP ViT-B/32 (weight 0.7) plus a MobileNetV3 ReID model (weight 0.3), combined into a normalized 512-d vector with a quality score. `save_embeddings` / `load_embeddings` use JSON |
| `person_clustering.py` | `PersonClusterer`. Hierarchical clustering tuned for precision (similarity 0.88, quality 0.5, minimum size 2) |
| `conservative_person_clustering.py` | Ultra-conservative variant: groups only near-duplicates from the same track or nearby times |
| `track_level_clustering.py`, `track_data_analyzer.py` | One cluster per track, for labeling. See [TRACK_CLUSTERING_ANALYSIS.md](TRACK_CLUSTERING_ANALYSIS.md) |
| `cluster_visual_inspector.py` | Grid image per cluster plus an HTML index for review |
| `cluster_labeling_tool.py` | Interactive command line. Commands: `label <id> <name>`, `create <name> <ids>` (mega-cluster), `show clusters`, `save`. Can also export training data |
| `refined_person_model.py` | Siamese network trained on labeled mega-clusters. Learns per-person thresholds. Commands: `--mode train --epochs 50` and `--mode predict` |
| `parameter_tuning_system.py`, `simple_resolution_test.py`, `crop_resolution_comparison.py`, `test_higher_resolution.py` | Tuning and resolution studies (conclusion: 224×224 is enough) |
| `analysis_config_with_person_recognition.yaml` | Demo config: one clip from Batch022 with the person-recognition keys filled in |

---

## Workflow

All outputs go under `~/Movies/EufySecurityVideos/record/person_recognition/`. Most scripts hard-code that root.

**1. Crops and embeddings** (Python API; there is no CLI yet):

```python
from person_detector import PersonDetector
from person_embedding import PersonEmbeddingGenerator

root = "/Users/GZ5MCM/Movies/EufySecurityVideos/record/person_recognition"
video = "/Volumes/SSK Drive/record/Batch022/T8600P102338033E_20240930085536.mp4"

detector = PersonDetector(crop_size=(224, 224), min_confidence=0.6, min_bbox_area=2000)
tracks = detector.detect_persons_in_video(video)
tracks = detector.extract_person_crops(video, tracks, output_dir=f"{root}/crops", max_crops_per_track=10)

embedder = PersonEmbeddingGenerator(device="mps")
embeddings = embedder.generate_embeddings_for_tracks(tracks)
embedder.save_embeddings(embeddings, f"{root}/embeddings/T8600P102338033E_20240930085536_embeddings.json")
```

**2. Cluster:** `python person_clustering.py` writes `clustering/clusters.json` and a report. Alternatives are `conservative_person_clustering.py` and `track_level_clustering.py`.

**3. Inspect:** `python cluster_visual_inspector.py`, then `open .../visual_inspection/cluster_inspection_index.html`.

**4. Label:** `python cluster_labeling_tool.py`. Option 1 is interactive labeling (`label 15 Person_A`, `create Person_A 15,18`, `save`). Option 2 generates training data.

**5. Train and predict:** `python refined_person_model.py --mode train --epochs 50`, then `--mode predict`. In code, call `model.predict_person(embedding)`, which returns the name and a confidence.

### Folder layout

```
record/person_recognition/
├── crops/                       # JPG crops, named <clip>_track<id>_frame<n>.jpg
├── embeddings/                  # *_embeddings.json
├── clustering/                  # clusters.json, cluster_report.txt, similarity_analysis.png
├── conservative_clustering/
├── track_level_clustering/
├── visual_inspection/           # cluster_XXX_grid.png, cluster_inspection_index.html
├── cluster_labeling/            # cluster_labels.json, mega_clusters.json, training_data.json
└── refined_model/               # siamese_model.pth, person_profiles.json, training_log.json
```

### Configuration keys (reserved in `tag_processing_config`)

The `TaggerConfig` dataclass already accepts these keys, but they do nothing until the integration exists: `enable_person_recognition`, `person_database_file`, `person_embeddings_file`, `person_crops_dir`, `person_crop_size` ([224, 224]), `person_min_confidence` (0.6), `person_min_bbox_area` (2000), `max_crops_per_track` (10), `embedding_device` ("mps"), `embedding_dim` (512), `clip_weight` (0.7), `reid_weight` (0.3), `similarity_threshold` (0.75), `auto_label_confidence` (0.8), `enable_auto_labeling`.

---

## Lessons learned

- **Precision first.** Clusters that mix two people are far more costly to fix than having two clusters per person. Over-segment, then merge by hand into mega-clusters.
- In the sample data, almost every track held a single detection (1,423 tracks for 1,423 embeddings), so track-level clustering equals per-crop clustering. Sampling more frames per track would make tracks more useful.
- Higher-resolution crops (384) barely changed clustering compared with 224.
- Generic CLIP and ReID embeddings alone do not reliably separate identities across days. That is why the pipeline adds manual labeling and a Siamese model trained on those labels.

## Troubleshooting

| Problem | Check |
|---|---|
| Too few clusters | `similarity_threshold` should be 0.88, with hierarchical clustering (`use_dbscan=False`) |
| Mixed people in a cluster | Raise the similarity threshold or `quality_threshold`, and raise the detection confidence |
| Inspector finds no crops | Crop filenames must match the embedding metadata (`<clip>_track<id>_frame<n>.jpg`) |
| Training fails | Needs labeled data (10 or more mega-clusters recommended) and PyTorch with MPS |

Next steps for this feature (family and friends recognition, linking with cross-camera episodes) are in [ROADMAP.md](ROADMAP.md).
