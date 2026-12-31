# Stories, video generation and dashboards

← Back to [README](../README.md)

`analysis_config.yaml` is the programmatic interface to the whole pipeline, and `video_analyzer.py` executes it:

```bash
python video_analyzer.py --config analysis_config.yaml [--debug] [--extended_format]
```

Each run does the following:

1. Loads every archive in `video_database_list` into one master database ([DATA_MANAGEMENT.md](DATA_MANAGEMENT.md)).
2. Loads the tag files in `tag_database_files` and attaches them to their clips ([OBJECT_DETECTION.md](OBJECT_DETECTION.md)).
3. Writes the whole database to `stories/videos.{yaml,csv,m3u,html}`.
4. Processes every story without `skip: true`, in order. The `process_stories: false` setting skips all stories.

The header comments of `analysis_config.yaml` are the authoritative reference for every key. This page explains how the pieces fit together.

---

## YAML mechanics

- `&name` defines an anchor and `*name` reuses it. The `directories:` and `person_recognition:` sections exist only to hold anchors.
- `!join [a, b, ...]` is a custom tag (`JoinPathsLoader` in `video_analyzer.py`) that joins path components, for example `!join [*root_database_remote, "/Batch093"]`.
- Required top-level keys: `video_database_list`, `output_directory`. Optional keys: `tag_database_files` (must be a list; use `[]` for none), `process_stories`, `stories`.

---

## A story = a query + actions

```yaml
stories:
  - name: '2026-12-27 BW hitting Caveman piano'   # also the output file name
    skip: false
    selectors:                                     # WHICH clips
      - date_regex: "2026-12-27"
        time_range: {start: '18:29:00', end: '18:31:00'}
        devices: ['Back Alleyway']
    video_generation: true                         # WHAT to produce
    video_generation_config:
      input_fragments:
        normalized_crop_roi: [0.0, 0.1, 0.29, 0.66]
```

Most stories in the config keep `skip: true`. Together they form a running log of past queries and highlight reels. To make a new story, copy the closest one and set `skip: false`.

### Selection

A clip is selected if it matches **any** selector in the list (OR). Within one selector, **all** given fields must match (AND).

| Selector field | Meaning |
|---|---|
| `devices` | List of camera names (see `devices.csv`) |
| `filenames` | Exact clip filenames |
| `date_range` | `{start, end}` in `YYYY-MM-DD`, inclusive; either side optional |
| `date_regex` | Regex on the date string: `"2026-12-[0-9]{2}"`, `"2024-07-04\|2024-05-17"` |
| `time_range` | `{start, end}` in `HH:MM:SS`. If `start > end`, it wraps past midnight |
| `duration_range` | `{min, max}` seconds |
| `weekdays` | For example `['saturday', 'sunday']` |
| `police_activity` | `true` keeps only clips the police detector flagged, and `false` keeps only unflagged ones. Clips not yet scanned are dropped. See [POLICE_DETECTION.md](POLICE_DETECTION.md) |

Story-level filters applied after the selectors (AND):

| Key | Meaning |
|---|---|
| `occupancy_status` | List from `OCCUPIED`, `NOT_OCCUPIED`, `UNKNOWN` (see [occupancy](DATA_MANAGEMENT.md#occupancy-calendar)) |
| `activity` | Keep only clips that are part of matching cross-camera episodes (`types`, `sequences`, `min_cameras`, `max_cameras`, `min_reliability`, `max_duration_s`, `exclude_false_positives`). See [CROSS_CAMERA_ACTIVITY.md](CROSS_CAMERA_ACTIVITY.md#story-activity-filter) |

Example combining both:

```yaml
  - name: '2026-12-xx Front door visitors (reliable)'
    selectors:
      - date_regex: "2026-12-[0-9]{2}"
    activity:
      types: ['street -> front door', 'front door -> street']
      min_reliability: 0.9
      max_duration_s: 600
```

### Actions and outputs

All outputs go to `output_directory` (`~/Movies/EufySecurityVideos/stories`) and are named after the story:

| Output | When |
|---|---|
| `<name>.yaml` | Always: the story definition |
| `<name>.csv` | Always: metadata of the selected clips |
| `<name>.m3u` | Always: playlist (open in VLC) |
| `<name>.html` | When at least one clip matched: Plotly activity graphs for the slice |
| `<name>_<model>_<task>_<fps>fps_tags.json` | `tag_processing: true` runs detection; if `false` and the file already exists, it is loaded instead ([OBJECT_DETECTION.md](OBJECT_DETECTION.md)) |
| `<name>_tags.mp4` | `tag_video_generation: true`: clips with detection boxes and track trails drawn on them |
| `<name>.mp4` | `video_generation: true`: trimmed, cropped and concatenated highlight video |

A story with no action is just a saved query. It is still useful for its playlist and dashboard.

---

## Video generation

`video_generator.py` (`VideoGenerator`) builds the highlight video with ffmpeg. It cuts each clip into a temporary `video_fragments_<id>/` folder, concatenates the pieces, encodes to a temp file, and finally moves the result into place.

| Key | Meaning |
|---|---|
| `input_fragments.offset_in_seconds` | Skip the start of each clip |
| `input_fragments.duration_in_seconds` | Keep this many seconds (default: to the end) |
| `input_fragments.enforce_16_9_aspect_ratio` | Crop to 16:9 first, needed when mixing cameras with different aspect ratios |
| `input_fragments.normalized_crop_roi` | `[left, top, right, bottom]` in 0–1, applied after the 16:9 crop |
| `output_video.width` | Output width; height keeps the aspect ratio (default: widest input) |
| `output_video.vcodec` | `h264` (default) or `h265`/`hevc` |
| `output_video.date_time_label` | `draw`, `fontsize`, `left_margin`, `top_margin`, `border_width`: burned-in timestamp |
| `output_video.enhance_audio` | Run the audio through DeepFilterNet (speech isolation) |
| `output_video.audio_atten_lim_db` | Cap noise suppression in dB (6–12 is gentle; default is unlimited) |
| `output_video.audio_post_filter` | Extra, more aggressive denoising pass |

**Audio enhancement** (`audio_enhancer.py`) is optional and needs a separate install (README §2.5). If it is not installed, the video keeps its original audio and an error is logged. `python audio_enhancer.py` runs a sweep of `atten_lim_db` values on sample clips so you can compare them by ear.

`python video_generator.py` runs a set of example generations whose inputs and outputs are hard-coded in its `__main__` block (needs the SSK drive).

---

## Dashboards

| Tool | Command | Data | Output |
|---|---|---|---|
| Per-story dashboard | automatic | The story's clips | `stories/<name>.html` |
| Whole-database dashboard | automatic | Every clip | `stories/videos.html` |
| Static dashboard | `python dashboard.py` | Hard-coded `record/{archive_000,001,002,backup}.csv` | `stories/video_analytics.html`, `filtered_videos.csv`, `video_database.yaml` |
| Interactive dashboard | `python dashboard_interactive.py [--port 8050] [--debug]` | Same hard-coded CSV list (no scanning, no tags) | Dash web app at http://localhost:8050 |

The interactive dashboard filters by date, time and camera, and shows daily and hourly graphs per camera. Its metric can be clip count ("Activity"), duration or file size. It can also **save the current filter as a story**: it builds a `Story` and processes it into the stories folder. Its styling comes from `dashboard_config.py` and `assets/custom.css`.

The graphs are built by `video_data_aggregator.py` (daily and hourly aggregation), `video_graph_creator.py` (Plotly figures) and `video_scatter_plots_creator.py` (per-clip scatter plots, currently disabled in the pipeline). Each of these modules has a `__main__` demo that writes to `stories/`.

> The dashboards and `occupancy.py` read a **hard-coded list of archive CSVs**. Add each new yearly archive to it ([DATA_MANAGEMENT.md](DATA_MANAGEMENT.md#starting-a-new-yearly-archive)).

---

## Code map

| Module | Role |
|---|---|
| `video_analyzer.py` | Entry point, `AnalysisConfig`, `JoinPathsLoader` |
| `story_creator.py` | `Story` dataclass: selection, filters and actions |
| `video_filter.py` | `VideoSelector`, `DateRange`, `TimeRange`, `DurationRange`, `VideoFilter` |
| `video_database.py` | `VideoDatabase`, `VideoDatabaseList` (scan or CSV cache) |
| `video_metadata.py` | `VideoMetadata`: filename parsing, ffprobe, CSV/M3U export |
| `video_generator.py` | `VideoGenerator`, `InputFragments`, `OutputVideo` |
| `audio_enhancer.py` | `AudioEnhancer` (DeepFilterNet) |
| `config.py` | `Config` singleton: `devices.csv` and output file suffixes |
| `logging_config.py` | `create_logger(__name__)` |
| `version_config.py`, `module_versions.py` | Environment checks |
| `yaml_utils.py`, `color_text.py` | Small utilities |
