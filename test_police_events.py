"""Tests for police incident clustering and tiering."""

from datetime import time

from police_activity_cache import PoliceActivityRecord
from police_events import PoliceIncident, cluster_flags, is_night


def _rec(device: str, dt: str, police: bool = True) -> PoliceActivityRecord:
    return PoliceActivityRecord(f"{device}_{dt}.mp4", device, dt, police, 0.9, "police_car", dt)


def test_is_night_wraps_midnight():
    assert is_night(time(23, 0)) and is_night(time(2, 0)) and is_night(time(16, 30))
    assert not is_night(time(7, 0)) and not is_night(time(12, 0))
    assert is_night(time(12, 0), time(9, 0), time(17, 0))


def test_tiers():
    rear = PoliceIncident([_rec("Balcony", "2026-12-08T14:13:00"), _rec("Garage", "2026-12-08T14:20:00")])
    front_night = PoliceIncident([_rec("Balcony", "2026-12-16T19:39:00"), _rec("Front Yard", "2026-12-16T19:45:00")])
    front_day = PoliceIncident([_rec("Balcony", "2026-12-03T10:33:00"), _rec("Front Yard", "2026-12-03T10:40:00")])
    assert rear.tier() == "A"
    assert front_night.tier() == "B"
    assert front_day.tier() == "C"
    assert front_day.tier(anchor_devices=["Front Yard"]) == "A"


def test_cluster_flags_splits_on_gap():
    recs = [
        _rec("Garage", "2026-12-08T19:20:00"),
        _rec("Back Gate", "2026-12-08T19:40:00"),
        _rec("Garage", "2026-12-08T21:00:00"),
        _rec("Garage", "2026-12-08T21:05:00", police=False),
    ]
    incs = cluster_flags(recs, window_minutes=30)
    assert [i.flag_count for i in incs] == [2, 1]
    assert incs[0].devices == ["Back Gate", "Garage"]
