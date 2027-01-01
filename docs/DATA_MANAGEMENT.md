# Data management

← Back to [README](../README.md)

This page covers where the video archive lives, how clips move from the cameras into the archive over time, and the hand-maintained data files: cameras, occupancy and caches.

---

## Storage layout

| Location | Contents | Notes |
|---|---|---|
| `~/Movies/EufySecurityVideos/python/EufyVideos` | Code (this repo), `analysis_config.yaml`, `devices.csv`, venv `myenv/` | Tracked by git ([GitHub](https://github.com/jbouguet/EufyVideos)) |
| `~/Movies/EufySecurityVideos/record/` | `backup/` (recent clips), metadata caches `archive_00N.csv` and `backup.csv`, `police_activity_cache.csv` | Local and **not** in git; back it up (see [Backing up](#backing-up-the-local-data)) |
| `~/Movies/EufySecurityVideos/stories/` | All generated outputs | Can be regenerated from the config |
| `/Volumes/SSK Drive/record/` | `Batch001` … `BatchNNN` raw clips, `tags_database/` | Primary archive, 1.8 TB exFAT USB drive |
| `/Volumes/Eufy Videos/record/` | Copy of the current year's Batches (Batch047+) and of the archive CSVs | Backup copy, 920 GB |

Two laptop constraints shaped this layout:

- `~/Documents` and `~/Desktop` are synced to OneDrive. Writing large videos there timed out, and the disk filled up, so nothing goes there. The old `~/Documents/EufySecurityVideos` copy was deleted in Dec 2026.
- Corporate DLP software blocks creating files on USB drives from the command line or from scripts. Copying with **Finder** works. Code never writes to `/Volumes/...`: every output goes under `~/Movies/...`. An "Operation not permitted" error on `/Volumes/...` is this block, not a bug.

All paths are set at the top of `analysis_config.yaml` (section `directories:`):

```yaml
root_database_local:  &root_database_local  "/Users/GZ5MCM/Movies/EufySecurityVideos/record"
stories_output:       &stories_output       "/Users/GZ5MCM/Movies/EufySecurityVideos/stories"
root_database_remote: &root_database_remote "/Volumes/SSK Drive/record"
```

The commented-out alternatives in the same block switch the remote root to the `Eufy Videos` drive, or to the older `Seagate Hub` drive. They also allow a "deep verification" mode, where both roots point at one drive to re-scan it completely.

---

## Clip lifecycle: HomeBase → backup → Batch → yearly archive

```
Eufy cameras ──► HomeBase storage
                     │  (manual copy, as often as wanted)
                     ▼
        ~/Movies/EufySecurityVideos/record/backup/       rescanned on every run (backup.csv)
                     │  (Finder copy once ~2,000 clips have accumulated)
                     ▼
        /Volumes/SSK Drive/record/BatchNNN/              + copy on /Volumes/Eufy Videos
                     │  (listed under the current year's archive in analysis_config.yaml)
                     ▼
        archive_00N  ── cached as record/archive_00N.csv  (one archive per calendar year)
```

Clip filenames come straight from Eufy: `<SERIAL>_<YYYYMMDDHHMMSS>.mp4`, for example `T8160P1123332B02_20261228070154.mp4`. The serial is mapped to a camera name through `devices.csv`. The timestamp is the trigger time.

### Archives and metadata caches

| Archive | Years | Batches | Cache | Clips |
|---|---|---|---|---|
| `archive_000` | Apr–Dec 2024 | Batch001–026 | `archive_000.csv` | ~52,000 |
| `archive_001` | 2025 | Batch027–046 | `archive_001.csv` | ~69,000 |
| `archive_002` | 2026 (complete) | Batch047–094 | `archive_002.csv` | ~123,600 |
| `backup` | newest | `record/backup` | `backup.csv` | ~1,200 |

Each entry of `video_database_list` in `analysis_config.yaml` loads one archive:

```yaml
- force_video_directories_scanning: false
  video_metadata_file: !join [*root_database_local, "/archive_002.csv"]
  video_directories: *archive_002
```

How `VideoDatabase.load_videos` decides what to read:

- If **all** directories exist **and** (`force_video_directories_scanning: true` **or** the CSV is missing), it scans every clip with ffprobe and **rewrites** the CSV. This is slow: several minutes per Batch.
- Otherwise it reads the CSV, which is fast.
- If neither the CSV nor the directories are available, the archive is skipped.

`backup` keeps `force_video_directories_scanning: true` permanently because it changes daily. The CSVs store **absolute clip paths** (`Full Path` column). If the drive is renamed or the files move, rebuild the CSVs by rescanning.

### Promoting `backup` to a Batch

Do this when `record/backup/` holds about 2,000 clips (check with `ls ~/Movies/EufySecurityVideos/record/backup | wc -l`). Batches usually hold 1,400–2,000 clips, and the first Batch of a year starts on Jan 1.

1. Find the next Batch number: `ls "/Volumes/SSK Drive/record" | grep Batch | tail -1`.
2. In **Finder**, create `/Volumes/SSK Drive/record/BatchNNN` and copy every `.mp4` from `record/backup/` into it.
3. In Finder, copy the same folder to `/Volumes/Eufy Videos/record/BatchNNN`.
4. Check the counts: `ls "/Volumes/SSK Drive/record/BatchNNN" | grep -v '^\._' | wc -l`. macOS creates `._*` stub files on exFAT drives, and these are ignored.
5. In `analysis_config.yaml`, append to the current year's archive:
   ```yaml
       - !join [*root_database_remote, "/BatchNNN"]
   ```
6. Set that archive's `force_video_directories_scanning: true`, run `python video_analyzer.py --config analysis_config.yaml` once, and then set it back to `false`.
7. Empty `record/backup/` (move the clips to the Trash).
8. Commit: `git commit -am "Added BatchNNN"`.

### Starting a new yearly archive

`archive_002` (2026) was closed with Batch094, which runs through 2026-12-31. 2027 clips start in `backup` and go into `archive_003`, beginning with Batch095.

On the first promotion of a new year (for example 2027, which becomes `archive_003`):

1. In `analysis_config.yaml`, under `directories:`, add:
   ```yaml
     # 2027 video archive
     archive_003: &archive_003
       - !join [*root_database_remote, "/BatchNNN"]
   ```
2. Add a `video_database_list` entry for it before the `backup` entry, with `force_video_directories_scanning: true` for the first run:
   ```yaml
   - force_video_directories_scanning: true
     video_metadata_file: !join [*root_database_local, "/archive_003.csv"]
     video_directories: *archive_003
   ```
3. Add `archive_003.csv` to the **hard-coded archive lists** in these files (search for `archive_002`): `dashboard.py`, `dashboard_interactive.py`, `occupancy.py`, `video_data_aggregator.py`, `video_graph_creator.py`, `video_scatter_plots_creator.py`, `test_occupancy_filter.py`, `test_occupancy_ml.py`.
4. Run the analyzer, then set the flag back to `false` once the year's Batches stop changing.

---

## Cameras: `devices.csv`

`devices.csv` maps camera serial numbers to location names. It has four columns:

```
Serial,Device,start_date,end_date
T8160P1123332B02,Garage,,2025-09-25
T8162T1024354A8B,Garage,2025-09-25,
T8162T1024354A8B,Balcony,,2025-09-24
T8160P1123332B02,Balcony,2025-09-26,
```

- Several serials can map to one location (after a hardware replacement), and one serial can map to different locations over time (after a swap). Empty dates mean open-ended. Both bounds are **inclusive**, and the first matching row wins.
- The **order of first appearance** of each name sets the order of cameras in every graph.
- The 13 current locations are Backyard, Back Alleyway, Back Gate, Garage, Corner Junction, Front Yard, Walkway, Front Door, Gateway, Balcony, Back Entrance, Front Entrance and Entryway.

When a camera is swapped, moved or re-aimed:

1. Update `devices.csv`. Close the old row with an `end_date` and add a new row with a `start_date`.
2. Record the change in `CHANGES` in `camera_topology.py`. If the field of view changed, also update `CAMERAS` and `EDGES` there (see [CROSS_CAMERA_ACTIVITY.md](CROSS_CAMERA_ACTIVITY.md)).
3. Metadata CSVs store the device name at scan time. To relabel existing clips, rescan the affected archives.
4. Run `pytest test_config_devices.py test_filename_parsing.py`.

---

## Occupancy calendar

`occupancy.py` labels each date as `OCCUPIED`, `NOT_OCCUPIED` or `UNKNOWN`. Stories can filter on it (`occupancy_status:`, see [STORIES.md](STORIES.md)). There are three modes:

| Mode | How it decides |
|---|---|
| `CALENDAR` (default) | Hand-maintained list `Occupancy.OCCUPANCY_CALENDAR` in `occupancy.py` |
| `HEURISTIC` | Daily Backyard activity above a threshold (15.5 clips/day) means occupied |
| `ML_MODEL` | Decision tree trained on daily per-camera activity, with the calendar as ground truth. It is saved as `occupancy_model.txt`/`.pkl`/`.png`, and falls back to `CALENDAR` if loading fails |

**Monthly update.** Extend the list of `("YYYY-MM-DD", "YYYY-MM-DD", OccupancyStatus.X)` tuples at the end of `OCCUPANCY_CALENDAR`. Both dates are inclusive, and dates that aren't listed are `UNKNOWN`. Then run:

```bash
python occupancy.py          # writes stories/daily_occupancies_*.csv and retrains occupancy_model.txt
pytest -q test_activity.py   # quick sanity check of the test suite
python test_occupancy_ml.py  # optional: train/save/load round trip on the real data
```

Commit the calendar change together with the updated model files (git history example: "Updated occupancy for November and December 2026").

---

## Caches and derived data

| File | Produced by | Notes |
|---|---|---|
| `record/archive_00N.csv`, `record/backup.csv` | `video_analyzer.py` (scan) | Metadata caches; rebuildable by rescanning |
| `record/police_activity_cache.csv` | `police_processor.py` | Append-only (WAL), one row per scanned clip. Rebuilding it means hours of GPU scanning, so back it up. `--compact` removes duplicate rows |
| `/Volumes/SSK Drive/record/tags_database/*_tags.json` | `tag_processing` stories | YOLO tag sets, loaded through `tag_database_files` |
| `stories/videos.{csv,m3u,html,yaml}` | every `video_analyzer.py` run | The whole database. `videos.csv` is the input of `activity_analysis.py` |
| `stories/activity_analysis/` | `activity_analysis.py` | Cross-camera report and CSVs |
| `stories/police/` | `police_test_run.py`, `police_processor.py --playlist` | Police playlists and event exports |

The `record/` folder also holds old snapshot copies `police_activity_cache.csv N.csv` (2 to 43) and `spikes_*.m3u` playlists from the Nov 2026 police investigation. Nothing reads them, so they can be archived or deleted.

---

## Backing up the local data

The raw clips have two copies (SSK and Eufy Videos). The local `record/` caches must be copied by hand. After each Batch promotion, and after each police scan, use **Finder** to copy these to `/Volumes/SSK Drive/record/` and `/Volumes/Eufy Videos/record/`:

- `record/archive_00N.csv`
- `record/police_activity_cache.csv`

Last verified on 2027-01-01: all archive CSVs, including `archive_002.csv` with Batch094, and the police cache were identical on both drives.

To check that the copies match:

```bash
for f in archive_000.csv archive_001.csv archive_002.csv police_activity_cache.csv; do
  cmp -s ~/Movies/EufySecurityVideos/record/$f "/Volumes/SSK Drive/record/$f" && echo "$f ok" || echo "$f DIFFERS"
done
```

They save hours of rescanning when you rebuild on a new Mac (see README §2.6).

---

## Helper scripts

| Script | Purpose |
|---|---|
| `list_mp4_files.sh` | Lists, and can rename, Eufy `.mp4` files per device in a folder. Edit `root_directory` and `execute_renaming=true` before using it. Dry-run by default |
| `install_packages.sh` | `pip install --upgrade pip` + `pip install -r requirements.txt --upgrade` (venv must already be active) |
| `video_parsing_performance_comparison.py` | Benchmarks metadata parsers on the configured directories (needs the drive) |
