# Cross-camera activity ("co-triggers")

← Back to [README](../README.md)

When someone walks around the property, several cameras trigger one after another. This module uses that pattern without decoding any video. It works only from trigger metadata (start time, duration, camera), so it covers the whole archive (all years, every camera) in seconds. It answers these questions:

- Which cameras really fire together, and how strongly? This is the measured **co-trigger graph**, compared against the declared camera layout.
- Which runs of triggers are probably **false positives** (wind, lights, rain)?
- What **episodes** (bursts of activity spanning cameras) happened, in which **order**? For example, someone came from the street to the front door.
- How **reliable** is a given multi-camera episode, meaning how unlikely it is to be a coincidence?
- Did a camera get **re-aimed, swapped or go offline**? This shows up as a change in its coupling over time.

---

## Components

| File | Role |
|---|---|
| `camera_topology.py` | Declared layout: `CAMERAS` (zone, indoor flag, notes), `EDGES` between cameras, `CHANGES` (hardware swaps and re-aims with dates) and the named `ACTIVITY_TYPES` |
| `activity_analysis.py` | Full analysis plus an HTML/CSV report (CLI) |
| `activity_model.py` | `ActivitySequenceModel`: reliability score for multi-camera episodes |
| `activity_filter.py` | `ActivityFilter` and `ActivityIndex`: the story `activity:` filter |
| `test_activity.py` | 7 tests on synthetic data |

### Camera topology

`EDGES` come in three kinds:

| Kind | Meaning | Example |
|---|---|---|
| `overlap` | Both cameras see the same area, so they trigger together (lag ≈ 0) | Front Yard ↔ Corner Junction |
| `adjacent` | Walkable transition, with a directional lag of seconds | Front Door → Gateway (left corridor) |
| `external` | Both see a third-party area (road, neighbor), so they can co-trigger with no one on the property | Garage ↔ Back Alleyway (right neighbor) |

The house layout sketch is in the docstring of `camera_topology.py`. Recorded `CHANGES` so far:

- Backyard and Front Yard hardware swaps (2024, 2025)
- Garage ⇄ Balcony hardware swap (2025-09-25)
- Balcony re-aimed at the front gate (2026-11-09). This was detected from the data: Front Yard co-triggering went from 0% to 80%

### Activity types

`ACTIVITY_TYPES` give names to patterns of cameras within one episode, ordered by first trigger. A pattern can be a `sequence`, `require_all`, `exclude`, `min_cameras` or `max_cameras`. Current types:

- Left corridor: `front -> back (left corridor)`, `back -> front (left corridor)`
- Front door: `street -> front door`, `front door -> street`, `enter front door`, `exit front door`
- Back: `backyard -> back gate`, `back gate -> backyard`, `backyard -> right corridor`, `right corridor -> backyard`
- Sliding door: `sliding door -> backyard`, `backyard -> sliding door`
- Front: `front yard crossing`, `front gate / street`
- Other: `service road`, `right neighbor (Back Alleyway only)`, `right neighbor (Garage + Back Alleyway)`

To add a type, add an `ActivityType` entry. It then becomes valid in story filters and in the report.

---

## Running the analysis

```bash
python video_analyzer.py --config analysis_config.yaml   # refreshes stories/videos.csv
python activity_analysis.py [--videos PATH] [--out DIR]
```

The defaults are `--videos ~/Movies/EufySecurityVideos/stories/videos.csv` and `--out <videos dir>/activity_analysis/`.

Pipeline:

1. **Load events.** Durations over 600 s are treated as corrupt.
2. **Streaks / false positives.** Finds runs of 30 or more back-to-back triggers on one camera (gaps ≤ 5 min). Each run gets an `fp_score` from 0 to 1: 60% lack of corroboration by informative neighbor cameras, 25% night time, 15% machine-regular re-triggering (low interval variation).
3. **Pair coupling.** For each pair of cameras, compares how often they fire within ±60 s of each other with a null model: the same events shifted by whole days (±1 to ±7), which keeps the daily rhythm. The result is the **lift**. Pairs with lift ≥ 3 and ≥ 50 hits count as informative neighbors.
4. **Coupling over time.** Monthly lift per pair, which reveals re-aims, swaps and outages.
5. **Episodes.** Chains triggers from any cameras with gaps ≤ 20 s. Records the camera order (`A → B → C`), the camera count, the time span and the matching activity types.
6. **Transitions and motifs.** Directed camera-to-camera transitions and frequent multi-camera sequences.
7. **Outages.** Cameras that are silent for 4 days or more.
8. **Reliability.** See the next section.

Outputs in `stories/activity_analysis/`:

| File | Content |
|---|---|
| `activity_report.html` | The readable report: coupling graph versus declared edges, false-positive periods, episodes, reliability |
| `pair_coupling.csv`, `coupling_over_time.csv` | Co-trigger lift per pair, overall and per month |
| `streaks.csv`, `false_positive_periods.csv` | Probable false-positive runs |
| `episodes.csv` | One row per multi-camera episode |
| `transitions.csv`, `motifs.csv` | Directed transitions and frequent sequences |
| `transition_reliability.csv`, `sequence_reliability.csv`, `activity_type_reliability.csv` | Reliability tables |

### Episode reliability (`activity_model.py`)

`ActivitySequenceModel` is a first-order Markov model over (next camera, lag bin). It is fitted twice:

- on the real data
- on **surrogate** data, where each camera's whole timeline is shifted by a random 5–60 minutes, so every multi-camera episode in it is a coincidence

For an episode, r is the ratio of its real density to its surrogate density, and `reliability = max(0, 1 − 1/r)`. So 0.9 means the sequence is about 10 times more likely to be real than chance. Single-camera episodes get no score (NaN).

---

## Story activity filter

Add an `activity:` block to a story to keep only clips that belong to matching episodes. It is applied after `selectors` (AND).

```yaml
  - name: '2026-12-xx Front door visitors (reliable)'
    selectors:
      - date_regex: "2026-12-[0-9]{2}"
    activity:
      types: ['street -> front door', 'front door -> street']   # names from ACTIVITY_TYPES
      sequences: ['Corner Junction -> Front Door']               # raw camera orders (OR with types)
      min_cameras: 2            # default 1
      max_cameras: 5
      min_reliability: 0.9      # 0–1; single-camera episodes fail it
      max_duration_s: 600
      exclude_false_positives: true   # default
```

The `ActivityIndex` behind the filter is built once over the **whole** database (every camera), then cached. That way episodes are found even when the story's selectors pick a subset of cameras. Clips missing from the index are dropped.

The interactive dashboard does not offer this filter yet. Its "Activity" metric is the clip count.

---

## Ideas

Next steps are in [ROADMAP.md](ROADMAP.md): combining episodes with object detections (person, car, dog), using known episode sequences to track one person across cameras, and linking episodes with person identities.
