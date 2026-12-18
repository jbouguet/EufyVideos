"""Tests for activity episodes, the sequence reliability model, and the story activity filter."""

from datetime import datetime, timedelta

import numpy as np
import pandas as pd
import pytest

import camera_topology as topo
from activity_analysis import build_episodes, prepare_events
from activity_filter import ActivityFilter, _parse_sequence
from activity_model import ActivitySequenceModel


def _synthetic_events(n_walks=400, n_noise=1500, seed=1) -> pd.DataFrame:
    """Walkway -> Front Door walks 5 s apart, plus independent Back Alleyway and Garage noise, over 60 days."""
    rng = np.random.default_rng(seed)
    t0 = pd.Timestamp("2026-01-01")
    span = 60 * 86400
    rows = []
    for s in np.sort(rng.uniform(0, span, n_walks)):
        rows.append(("Walkway", t0 + pd.Timedelta(seconds=float(s)), 10.0))
        rows.append(("Front Door", t0 + pd.Timedelta(seconds=float(s) + 5), 10.0))
    for cam in ("Back Alleyway", "Garage"):
        for s in rng.uniform(0, span, n_noise):
            rows.append((cam, t0 + pd.Timedelta(seconds=float(s)), 10.0))
    raw = pd.DataFrame(rows, columns=["device", "t", "Duration"])
    raw["filename"] = [f"f{i}.mp4" for i in range(len(raw))]
    return prepare_events(raw)


def test_activity_type_matching():
    at = topo.ACTIVITY_TYPES["street -> front door"]
    assert at.matches(["Front Yard", "Balcony", "Walkway", "Front Door"])
    assert not at.matches(["Front Door", "Walkway", "Front Yard"])
    svc = topo.ACTIVITY_TYPES["service road"]
    assert svc.matches(["Back Gate", "Garage"])
    assert not svc.matches(["Back Gate", "Garage", "Backyard"])
    alone = topo.ACTIVITY_TYPES["right neighbor (Back Alleyway only)"]
    assert alone.matches(["Back Alleyway"]) and not alone.matches(["Back Alleyway", "Garage"])


def test_episodes_chain_cameras():
    df = _synthetic_events(n_walks=50, n_noise=0)
    eps, ep = build_episodes(df)
    assert len(eps) == 50
    assert (eps["sequence"] == "Walkway → Front Door").all()
    assert ep.notna().all()


def test_model_separates_real_coupling_from_chance():
    df = _synthetic_events()
    model = ActivitySequenceModel(n_surrogates=4).fit(df)
    seq = model.sequence_reliability.set_index("sequence")
    assert seq.loc["Walkway → Front Door", "reliability"] > 0.9

    scores, ep = model.score(df)
    eps, _ = build_episodes(df)
    e = eps.merge(scores, on="episode")
    walks = e[e.sequence == "Walkway → Front Door"]
    assert walks["reliability"].median() > 0.9
    # Pure coincidences between the two independent noise cameras
    chance = e[e.sequence.isin(["Back Alleyway → Garage", "Garage → Back Alleyway"])]
    assert len(chance) > 5
    assert chance["reliability"].median() < 0.5
    # A real walk with a noise clip inside: the weakest link points at the noise camera
    mixed = e[(e.n_cameras == 3) & e.sequence.str.contains("Walkway") & e.sequence.str.contains("Front Door")]
    if len(mixed):
        assert mixed["weakest_link"].str.contains("Back Alleyway|Garage").all()
    assert e.loc[e.n_cameras == 1, "reliability"].isna().all()


def test_parse_sequence():
    assert _parse_sequence("Front Door -> Gateway → Backyard") == ("Front Door", "Gateway", "Backyard")
    assert _parse_sequence(["Front Door", "Gateway"]) == ("Front Door", "Gateway")


def test_filter_validation():
    with pytest.raises(ValueError):
        ActivityFilter.from_dict({"types": ["not a type"]})
    with pytest.raises(ValueError):
        ActivityFilter.from_dict({"sequences": ["Front Door -> Moon"]})
    with pytest.raises(ValueError):
        ActivityFilter.from_dict({"min_reliability": 2})
    with pytest.raises(ValueError):
        ActivityFilter.from_dict({"typo": 1})
    f = ActivityFilter.from_dict({"types": "service road", "min_reliability": 0.5})
    assert f.types == ["service road"] and f.exclude_false_positives


def test_filter_matching_episodes():
    eps = pd.DataFrame(
        {
            "sequence": ["Walkway → Front Door", "Back Gate → Garage", "Back Alleyway"],
            "activities": ["", "service road", "right neighbor (Back Alleyway only)"],
            "n_cameras": [2, 2, 1],
            "span_s": [20.0, 30.0, 15.0],
            "reliability": [0.95, 0.4, np.nan],
        },
        index=[10, 11, 12],
    )
    assert list(ActivityFilter.from_dict({"types": ["service road"]}).matching_episodes(eps)) == [11]
    assert list(ActivityFilter.from_dict({"sequences": ["Walkway -> Front Door"]}).matching_episodes(eps)) == [10]
    assert list(ActivityFilter.from_dict({"min_reliability": 0.5}).matching_episodes(eps)) == [10]
    assert list(ActivityFilter.from_dict({"max_cameras": 1}).matching_episodes(eps)) == [12]


def test_story_parses_activity_block():
    from story_creator import Story

    s = Story.from_dict({"name": "x", "activity": {"types": ["street -> front door"], "min_reliability": 0.8}})
    assert s.activity is not None and s.activity.min_reliability == 0.8
    assert Story.from_dict({"name": "y", "activity": {}}).activity is not None
    assert Story.from_dict({"name": "z"}).activity is None
    with pytest.raises(ValueError):
        Story.from_dict({"name": "bad", "activity": {"types": ["nope"]}})
