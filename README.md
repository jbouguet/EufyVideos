# EufyVideos

Python library and tools for managing, analyzing and mining a home-security video archive recorded by Eufy cameras (13 camera locations since April 2024, about 245,000 clips by the end of 2026).

What it does:

- **Archive management**: indexes every clip (date, time, camera, duration, resolution) into cached metadata CSVs. Clips are spread across an external drive (yearly archives of numbered Batches) and a local `backup` folder of recent clips.
- **Stories**: a YAML query language. Each story selects a slice of the archive (dates, times, cameras, occupancy, cross-camera activity, police flags) and can render it as a playlist, an HTML dashboard, a highlight video, or a video with detection boxes drawn on it.
- **Dashboards**: static Plotly HTML graphs and an interactive Dash web app showing activity per camera, per day and per hour.
- **AI features**: YOLO object detection and tracking ("tags"), cross-camera activity analysis ("co-triggers"), a police-presence detector, occupancy detection, speech enhancement for audio, and an experimental person-recognition pipeline.

This README covers setup and routine use. Each feature has its own page; see [Documentation map](#documentation-map).

---

## Documentation map

| Document | What it covers |
|---|---|
| **README.md** (this file) | Overview, rebuilding everything on a new Mac, daily/monthly/yearly routine, where everything is |
| [docs/DATA_MANAGEMENT.md](docs/DATA_MANAGEMENT.md) | Storage layout, the `backup` → Batch → archive lifecycle, cameras (`devices.csv`), occupancy calendar, caches, backups |
| [docs/STORIES.md](docs/STORIES.md) | `analysis_config.yaml` and the story query language: selectors, filters, video generation, audio enhancement, outputs, dashboards |
| [docs/OBJECT_DETECTION.md](docs/OBJECT_DETECTION.md) | YOLO/Florence-2 detection and tracking ("tags"), tag files, tag videos, benchmarks |
| [docs/CROSS_CAMERA_ACTIVITY.md](docs/CROSS_CAMERA_ACTIVITY.md) | Camera topology, co-trigger coupling, multi-camera episodes, activity types, the story `activity` filter |
| [docs/POLICE_DETECTION.md](docs/POLICE_DETECTION.md) | YOLO + CLIP police detector, the scan cache, incident tiers, confirmed events, VLM next step |
| [docs/PERSON_RECOGNITION.md](docs/PERSON_RECOGNITION.md) | Person crops, CLIP + ReID embeddings, clustering, labeling, Siamese refinement (experimental) |
| [docs/TRACK_CLUSTERING_ANALYSIS.md](docs/TRACK_CLUSTERING_ANALYSIS.md) | Notes on track-level clustering for person labeling (supplement to the page above) |
| [docs/TESTING.md](docs/TESTING.md) | The pytest suite and the standalone test, demo and benchmark scripts |
| [docs/ROADMAP.md](docs/ROADMAP.md) | Status of each feature, known issues, and next ideas (detections × co-triggers, family and friends recognition) |
| [CLAUDE.md](CLAUDE.md) | Short orientation for AI coding assistants working in this repo |

---

## 1. Folder layout

Everything lives under `~/Movies/EufySecurityVideos`. **Do not use `~/Documents` or `~/Desktop`**: on this laptop both are synced to OneDrive, which caused write timeouts during video encoding and filled the disk.

```
~/Movies/EufySecurityVideos/
├── python/EufyVideos/          # this git repo (code, configs, devices.csv, venv `myenv/`)
├── record/                     # local data
│   ├── backup/                 # newest clips copied from the HomeBase, not yet in a Batch
│   ├── archive_000.csv         # metadata cache: 2024 archive (Batch001–026)
│   ├── archive_001.csv         # metadata cache: 2025 archive (Batch027–046)
│   ├── archive_002.csv         # metadata cache: 2026 archive (Batch047–094, complete)
│   ├── backup.csv              # metadata cache for backup/ (rebuilt on every run)
│   └── police_activity_cache.csv   # police detector results, one row per clip
└── stories/                    # every generated output (playlists, dashboards, videos, reports)

/Volumes/SSK Drive/record/      # primary external archive (exFAT USB drive)
├── Batch001 … Batch094/        # raw .mp4 clips, ~2,000 per Batch
└── tags_database/              # saved YOLO tag files (*_tags.json)

/Volumes/Eufy Videos/record/    # backup copy of the current year's Batches (Batch047+)
```

See [docs/DATA_MANAGEMENT.md](docs/DATA_MANAGEMENT.md) for details.

---

## 2. Rebuilding everything on a new Mac

These steps rebuild the whole project from scratch on Apple-silicon macOS. Each block can be pasted into Terminal.

### 2.1 System tools

```bash
# Homebrew (skip if `brew --version` already works)
/bin/bash -c "$(curl -fsSL https://raw.githubusercontent.com/Homebrew/install/HEAD/install.sh)"

brew install python@3.12 ffmpeg git gh
brew install rust            # only needed for the optional audio enhancement (2.5)
```

Python **3.12** is recommended. 3.13 also works; 3.11 and older are not supported.

### 2.2 Folders

```bash
mkdir -p ~/Movies/EufySecurityVideos/{python,record/backup,stories}
```

### 2.3 Code

```bash
gh auth login                                   # one time, to access GitHub
git config --global user.name  "Your Name"
git config --global user.email "your@email.com"

cd ~/Movies/EufySecurityVideos/python
git clone https://github.com/jbouguet/EufyVideos.git
cd EufyVideos
```

The repo must end up at `~/Movies/EufySecurityVideos/python/EufyVideos`. Several scripts hard-code `/Users/GZ5MCM/Movies/EufySecurityVideos/...` (see [Hard-coded paths](#5-hard-coded-paths)).

### 2.4 Python environment

```bash
/opt/homebrew/bin/python3.12 -m venv myenv
source myenv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt          # or: ./install_packages.sh (same thing)

python -c "from version_config import verify_environment; verify_environment(raise_on_error=True)"
```

Key version constraints:

| Dependency | Version | Why |
|---|---|---|
| Python | >=3.12, <3.14 | |
| plotly | ==5.24.1 | Plotly 6.x breaks graph orientations |
| pandas | >=2.2, <3 | |
| numpy | 2.x | required by current scipy/opencv |
| ffmpeg | any recent | installed by Homebrew, used for probing and encoding |

The YOLO weights (`yolo11n.pt`, `yolo11x.pt`, `yolo26*.pt`) are committed to the repo. Other weights, plus the CLIP, ReID and Florence-2 models, download automatically on first use.

### 2.5 Optional: audio enhancement (DeepFilterNet)

Needed only for `enhance_audio: true` in a story (speech isolation and noise removal). These packages pin `numpy<2`, so they are deliberately **not** installed by `requirements.txt` and must be installed without their dependencies:

```bash
brew install rust                                   # builds the native extension
pip install --no-deps deepfilternet==0.5.6 deepfilterlib==0.5.6
pip install torchcodec
python test_audio_enhancer.py                       # optional check (uses macOS `say`)
```

`audio_enhancer.py` automatically patches two torchaudio APIs that DeepFilterNet 0.5.6 still expects.

### 2.6 Data

1. **Plug in the SSK drive.** It must mount as `/Volumes/SSK Drive`. If it mounts under another name, change `root_database_remote` at the top of `analysis_config.yaml`.
2. **Restore the metadata caches** (`archive_00N.csv`) into `~/Movies/EufySecurityVideos/record/`. They store absolute clip paths such as `/Volumes/SSK Drive/record/Batch047/…`. There are two ways:
   - Copy them from a backup, for example from the drive's `record/` folder. This only works if the drive name is unchanged.
   - Or rebuild them: in `analysis_config.yaml`, set `force_video_directories_scanning: true` on each archive, run the analyzer once (this takes a while), then set them back to `false`.
3. Optionally copy `police_activity_cache.csv` into `record/` so police filters and reports work without rescanning.
4. Copy any new clips from the HomeBase into `record/backup/`.

### 2.7 First run

```bash
cd ~/Movies/EufySecurityVideos/python/EufyVideos
source myenv/bin/activate
python video_analyzer.py --config analysis_config.yaml
pytest                                  # 26 tests, no data needed, ~5 s
```

The first command loads every archive and writes `videos.{csv,m3u,html,yaml}` for the whole database to `~/Movies/EufySecurityVideos/stories/`. It then processes every story that does not have `skip: true`.

### 2.8 Optional: VS Code

1. Install [VS Code](https://code.visualstudio.com/). In the Command Palette (`Cmd+Shift+P`), run **Shell Command: Install 'code' command in PATH**.
2. Install the extensions with `chmod +x VSCode/install-extensions.sh && ./VSCode/install-extensions.sh`. This installs Python, black, pylint, ruff, Jupyter, YAML, rainbow-csv and Copilot.
3. Install the settings with `cp VSCode/settings.json "$HOME/Library/Application Support/Code/User/settings.json"`. They turn on black format-on-save and a ruler at 120.
4. Open `EufyVideos.code-workspace`. Then run `Cmd+Shift+P` → **Python: Select Interpreter** → `./myenv/bin/python`.

---

## 3. Using it over time

Run all commands from the repo folder with the venv active (`source myenv/bin/activate`).

### Each time new clips are collected

1. Copy new clips from the HomeBase storage into `~/Movies/EufySecurityVideos/record/backup/`.
2. Add or edit a story in `analysis_config.yaml` (for example the running `'2026-12-xx'` month story) and run:
   ```bash
   python video_analyzer.py --config analysis_config.yaml
   ```
   `backup` is rescanned on every run, so new clips show up right away.
3. Browse the results in `~/Movies/EufySecurityVideos/stories/`: open `<story>.html` in a browser or `<story>.m3u` in VLC. You can also use the interactive dashboard (`python dashboard_interactive.py`, then go to http://localhost:8050).

### When `backup/` reaches about 2,000 clips: promote it to a Batch

1. In **Finder**, create `/Volumes/SSK Drive/record/BatchNNN` (the next number) and copy the clips from `record/backup/` into it. Use Finder: the laptop's security software blocks command-line and script file creation on USB drives.
2. Also copy them to `/Volumes/Eufy Videos/record/BatchNNN` (backup copy).
3. In `analysis_config.yaml`, append `- !join [*root_database_remote, "/BatchNNN"]` to the current year's archive. Set that archive's `force_video_directories_scanning: true`, run the analyzer once, then set it back to `false`.
4. Empty `record/backup/` and commit (`git commit -am "Added BatchNNN"`).

Full checklist: [docs/DATA_MANAGEMENT.md](docs/DATA_MANAGEMENT.md#promoting-backup-to-a-batch).

### Each month

- **Occupancy**: extend `Occupancy.OCCUPANCY_CALENDAR` in `occupancy.py` with the dates the house was occupied or empty. To retrain the ML model, run `python occupancy.py`. See [docs/DATA_MANAGEMENT.md](docs/DATA_MANAGEMENT.md#occupancy-calendar).
- **Police scan** (optional): `caffeinate -i python police_processor.py --start-date YYYY-MM-01`, then `python police_events.py --start-date YYYY-MM-01`. See [docs/POLICE_DETECTION.md](docs/POLICE_DETECTION.md).
- **Cross-camera report** (optional): `python activity_analysis.py`. This reads `stories/videos.csv` and writes `stories/activity_analysis/activity_report.html`. See [docs/CROSS_CAMERA_ACTIVITY.md](docs/CROSS_CAMERA_ACTIVITY.md).

### Each new year: start a new archive

Create `archive_00N` (for example `archive_003` for 2027) in `analysis_config.yaml`, together with its `video_database_list` entry. Then add `archive_00N.csv` to the hard-coded archive lists in the dashboard, occupancy and test scripts. The step-by-step list is in [docs/DATA_MANAGEMENT.md](docs/DATA_MANAGEMENT.md#starting-a-new-yearly-archive).

### When cameras move or are swapped

Edit `devices.csv` (serial → camera name, with date ranges) and, if the layout changed, `camera_topology.py`. See [docs/DATA_MANAGEMENT.md](docs/DATA_MANAGEMENT.md#cameras-devicescsv).

---

## 4. Main entry points

| Command | What it does | Docs |
|---|---|---|
| `python video_analyzer.py --config analysis_config.yaml [--debug]` | Loads the full database and runs all active stories | [STORIES](docs/STORIES.md) |
| `python dashboard_interactive.py [--port 8050]` | Dash web app: filter, explore, and save a filter as a story | [STORIES](docs/STORIES.md#dashboards) |
| `python dashboard.py` | Static Plotly dashboard of the full database | [STORIES](docs/STORIES.md#dashboards) |
| `python occupancy.py` | Builds occupancy tables and trains the occupancy model | [DATA_MANAGEMENT](docs/DATA_MANAGEMENT.md#occupancy-calendar) |
| `python activity_analysis.py` | Cross-camera co-trigger and episode report | [CROSS_CAMERA_ACTIVITY](docs/CROSS_CAMERA_ACTIVITY.md) |
| `python police_processor.py --show-status` | Police detector scan, status, recalibration, playlists | [POLICE_DETECTION](docs/POLICE_DETECTION.md) |
| `python police_events.py` | Groups police flags into multi-camera incidents (tiers A/B/C) | [POLICE_DETECTION](docs/POLICE_DETECTION.md) |
| `python tag_visualizer.py` | Demo: renders a video with detection boxes | [OBJECT_DETECTION](docs/OBJECT_DETECTION.md) |
| `pytest` | Unit tests (no data needed) | [TESTING](docs/TESTING.md) |

---

## 5. Hard-coded paths

Most scripts read their paths from `analysis_config.yaml`. These have absolute paths in their code, so update them if the folder layout or the drive name changes:

- `/Users/GZ5MCM/Movies/EufySecurityVideos/record/{archive_000,archive_001,archive_002,backup}.csv` in `dashboard.py`, `dashboard_interactive.py`, `occupancy.py`, `video_data_aggregator.py`, `video_graph_creator.py`, `video_scatter_plots_creator.py`, `test_occupancy_filter.py` and `test_occupancy_ml.py`
- `.../record/police_activity_cache.csv` in `police_activity_cache.py`
- `.../stories/videos.csv` (input) in `activity_analysis.py`
- `.../record/person_recognition/...` in the person-recognition scripts
- `/Volumes/SSK Drive/record/BatchNNN/...` in the `__main__` demo blocks of `video_generator.py`, `video_metadata.py`, `audio_enhancer.py` and `yolo_performance_benchmark.py`

To find them all: `grep -rn "/Users/GZ5MCM\|/Volumes/" --include=*.py .`

---

## 6. Troubleshooting

| Symptom | Fix |
|---|---|
| `ffprobe` / `ffmpeg` not found | `brew install ffmpeg` |
| Graphs look rotated or wrong | `pip install plotly==5.24.1` |
| `pip install -r requirements.txt` wants to downgrade numpy | Make sure the DeepFilterNet lines stay commented out (see 2.5) |
| "Operation not permitted" when writing to `/Volumes/...` | Corporate DLP blocks scripted file creation on USB drives. Copy with Finder, and write outputs under `~/Movies/...` |
| Archive loads 0 videos | Drive not mounted, or mounted under another name. Check `root_database_remote` |
| "Tag file not found" warning | A file listed in `tag_database_files` is missing. The warning is harmless, but remove the entry or restore the file |
| Video encoding times out | The output folder is under OneDrive (`~/Documents`, `~/Desktop`). Use `~/Movies/...` |
| `Logging error ... I/O operation on closed file` at the end of pytest | Harmless torch logging noise at exit |
| Environment check fails | Rerun `verify_environment` and fix each reported version |
