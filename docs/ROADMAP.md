# Status and roadmap

← Back to [README](../README.md)

This is a snapshot of where each feature stands (end of December 2026), with the known issues and the next ideas. Update it as features move.

---

## Feature status

| Feature | Status | Docs |
|---|---|---|
| Archive indexing (Batches, yearly archives, CSV caches) | Production | [DATA_MANAGEMENT](DATA_MANAGEMENT.md) |
| Date-aware camera mapping (`devices.csv`) | Production | [DATA_MANAGEMENT](DATA_MANAGEMENT.md#cameras-devicescsv) |
| Stories: selectors, playlists, per-story dashboards | Production | [STORIES](STORIES.md) |
| Highlight video generation (trim, crop, 16:9, labels) | Production | [STORIES](STORIES.md#video-generation) |
| Audio speech enhancement (DeepFilterNet) | Working, optional install | [STORIES](STORIES.md#video-generation) |
| Static and interactive dashboards | Production | [STORIES](STORIES.md#dashboards) |
| Occupancy (calendar, heuristic, ML) | Production. The calendar is maintained by hand each month | [DATA_MANAGEMENT](DATA_MANAGEMENT.md#occupancy-calendar) |
| YOLO / Florence-2 detection and tracking (tags) | Working, run per story | [OBJECT_DETECTION](OBJECT_DETECTION.md) |
| Cross-camera co-triggers, episodes, reliability, story `activity` filter | Working (Dec 2026) | [CROSS_CAMERA_ACTIVITY](CROSS_CAMERA_ACTIVITY.md) |
| Police vehicle detection, cache, incidents and tiers | Working. About 99.9% of 5 cameras scanned | [POLICE_DETECTION](POLICE_DETECTION.md) |
| Police officers on foot | Not solved by CLIP. A VLM skeleton exists | [POLICE_DETECTION](POLICE_DETECTION.md#officer-detection) |
| Person recognition (embeddings, clustering, labeling, Siamese) | Experimental. Not integrated into stories, and its data needs regenerating | [PERSON_RECOGNITION](PERSON_RECOGNITION.md) |

---

## Known issues

- **Person-recognition data is missing.** `record/person_recognition/` and `person_recognition_tags.json` are not on the laptop or on either drive. The `tag_database_files` entry was commented out in Dec 2026.
- **Hard-coded paths.** The archive CSV list is repeated in 8 scripts. The police cache, `videos.csv` and the person-recognition roots are also hard-coded (README §5). Each new yearly archive means editing those files. A shared helper that reads `analysis_config.yaml` would remove this.
- **The local caches are backed up by hand.** Copy them to both drives with Finder after changes ([DATA_MANAGEMENT](DATA_MANAGEMENT.md#backing-up-the-local-data)). They were last verified in sync on 2027-01-01.
- **The `/tmp` officer reference crops are gone.** They are needed before resuming the VLM officer detector.
- `tag_processor.py`'s `__main__` demo expects `record/videos_in_batches.csv`, which no longer exists.
- `Yolo10*` model names map to `yolo10*.pt`, while Ultralytics publishes `yolov10*.pt`. This is untested.
- The interactive dashboard has no cross-camera `activity` filter yet.
- Old snapshot files `record/police_activity_cache.csv N.csv` can be cleaned up.

Fixed in the Dec 2026 documentation pass:
- `requirements.txt` no longer installs DeepFilterNet, which used to downgrade numpy.
- `pytest` no longer aborts. The orphaned Streamlit labeling GUI test and launcher were removed.
- The tags database now points at the SSK drive.
- The alternate configs now point at the SSK drive.
- `list_mp4_files.sh` now reads the 4-column `devices.csv`.

---

## Next ideas

### 1. Detections × cross-camera episodes

Today episodes come only from trigger timing, while tags come only from per-clip pixels. Combining the two would let you:

- **Confirm episodes by content.** Run YOLO on the clips of multi-camera episodes only (a small subset), and label each episode with what moved: person, car, dog, cat, nothing. This would filter out wind and light false positives much better than timing alone, and the result is cheap to cache per episode.
- **Episode-level stories.** For example: "person on `street -> front door` with no exit within 10 min", "car + person on driveway at night", "dog in backyard while NOT_OCCUPIED".
- **Calibrate reliability.** Compare `ActivitySequenceModel` reliability with "person detected on ≥2 cameras" to validate the model, and tune `min_reliability` defaults.
- **Police plus episodes.** Police flags that fall inside an episode reaching an anchor camera are already tier A. Episodes could supply the camera sequence of a visit (arrival → door → departure).

Building blocks that already exist: `ActivityIndex` (episodes per clip), `TagProcessor` (tags per clip), `VideoTags.to_videos`, and the `police_activity_cache` pattern (an append-only per-clip cache that can be resumed).

### 2. Recognizing family and friends

- Regenerate a small, well-chosen labeled set: a few days with known household members and frequent visitors, on the best-lit cameras (Front Door, Walkway, Entryway).
- Use **episodes to link tracks across cameras**. Within one reliable episode, consecutive cameras very likely see the same person. That gives free positive pairs for the Siamese model, and lets one label spread across the whole episode.
- Integrate into stories: implement the `enable_person_recognition` branch in `TagProcessor`, so that tag files carry identity labels and selectors can filter on a person.
- Consider face-based models for cameras with close-up views (Front Door, Entryway) next to the body-level CLIP and ReID embeddings.
- Privacy: keep identity labels and embeddings local under `~/Movies/...`, never in git.

### 3. Vision-language model checks

`police_vlm_detector.py` already defines a generic `VlmClassifierConfig` (YOLO crop → Claude prompt → JSON). The same pattern fits officer detection, "package delivered", leashed or unleashed dogs, or describing what happens in an episode. Run it only on candidates found by cheaper stages (episodes plus YOLO) to keep cost low.

### 4. Housekeeping

- Centralize paths: one helper that reads `analysis_config.yaml` for every script.
- Optionally automate the Batch promotion checklist (as a dry-run script that prints the Finder steps and the YAML lines to add).
- Add the `activity` filter to the interactive dashboard.
