"""
Declared camera topology: prior knowledge of where each camera sits and how
people can move between their fields of view.

This is the "hypothesis graph". `activity_analysis.py` measures the empirical
coupling between cameras from the historical trigger record and compares it
against this declaration, so mistakes or stale entries here show up as
"declared but not observed" (or "observed but not declared") edges.

Edge kinds
----------
overlap   Both cameras see the same physical area. A single subject triggers
          both nearly simultaneously (lag ~0 s, either order).
adjacent  Walkable transition: a subject leaves one field of view and enters
          the other a few seconds to tens of seconds later (directional lag).
external  Both cameras see a third-party area (road, neighbor yard), so they
          can co-trigger on activity that never enters the property.

House layout (looking at the house from the front road):

    road / sidewalk
    -------------------------------------------------------------
     [Balcony, high]  ->  front gate
     [Front Yard]  (left front)  <-- front yard -->  [Corner Junction] (right front)
     [Walkway] (next to Front Yard, facing the walkway) -> [Front Door] (left)
           |                                                  |
     left corridor  <- [Gateway] (back-left, faces corridor)  right corridor
           |                                                  [Back Alleyway]
     [Backyard] (back-left corner) --- back wall of house ---  (sees right neighbor yard)
     [Back Entrance] (interior, sliding door -> Backyard)
           |
     detached garage: [Garage] (left corner; driveway, right neighbor)
                      [Back Gate] (left gate, faces back service road)
    -------------------------------------------------------------
    back service road

False positives are single-camera: cameras sharing a field of view see it
from different vantage points and are not fooled by the same pattern (e.g.
Front Yard fires on parked-car lights behind the mailbox, Balcony does not).
Co-firing of an informative neighbor is therefore strong evidence of real
activity.

Interior: Front Door -> [Entryway] (floor, behind door) -> [Front Entrance]
(living room, faces front door); [Back Entrance] (family room sliding door).
"""

from dataclasses import dataclass, field
from datetime import date
from typing import Dict, List, Optional, Tuple


@dataclass(frozen=True)
class Camera:
    name: str
    zone: str  # front, left_side, back, right_side, garage, interior
    indoor: bool = False
    notes: str = ""


@dataclass(frozen=True)
class Edge:
    a: str
    b: str
    kind: str  # overlap | adjacent | external
    notes: str = ""


@dataclass(frozen=True)
class CameraChange:
    camera: str
    when: Optional[date]  # None = date unknown; analysis tries to locate it
    kind: str  # reposition | hardware_swap | offline
    notes: str = ""


CAMERAS: Dict[str, Camera] = {
    c.name: c
    for c in [
        Camera(
            "Front Yard",
            "front",
            notes="Left front corner; tilted up after the fence install to see fence, gate and road. FP source: parked-car lights partially occluded by the mailbox",
        ),
        Camera("Corner Junction", "front", notes="Right front corner; sees front yard from the right"),
        Camera("Balcony", "front", notes="High vantage; front gate, sidewalk, road"),
        Camera("Walkway", "front", notes="Next to Front Yard, faces walkway to front door"),
        Camera("Front Door", "left_side", notes="Front door on the left side of the house"),
        Camera("Gateway", "left_side", notes="Back-left corner, faces left corridor toward front door"),
        Camera(
            "Backyard",
            "back",
            notes="Back-left corner; sliding door traffic always triggers it. No shared FOV. FP sources: BBQ grill, table cover, rain",
        ),
        Camera(
            "Back Alleyway",
            "right_side",
            notes="Right corridor (dead end: outdoor shower, hose); dominated by right neighbor's backyard, often at night",
        ),
        Camera(
            "Garage",
            "garage",
            notes="Garage left corner; driveway, right neighbor's garage. FP sources: neighbor trash, sprinkler water runoff",
        ),
        Camera(
            "Back Gate",
            "garage",
            notes="Left gate past garage; faces back service road and back neighbors' garages. FP source: trash cans and clutter across the road",
        ),
        Camera("Entryway", "interior", indoor=True, notes="Floor camera behind the front door"),
        Camera("Front Entrance", "interior", indoor=True, notes="Living room, faces front door"),
        Camera("Back Entrance", "interior", indoor=True, notes="Family room, faces backyard sliding door"),
    ]
}

EDGES: List[Edge] = [
    # Front of house
    Edge("Front Yard", "Corner Junction", "overlap", "Front yard seen from left and right"),
    Edge("Front Yard", "Balcony", "overlap", "Front gate (since Balcony reposition)"),
    Edge("Front Yard", "Walkway", "adjacent", "Co-located, facing opposite ways"),
    Edge("Walkway", "Front Door", "overlap", "Walkway leading to the front door"),
    Edge("Balcony", "Corner Junction", "external", "Road / sidewalk (hypothesis)"),
    # Left corridor to the back
    Edge("Front Door", "Gateway", "adjacent", "Left corridor"),
    Edge("Gateway", "Backyard", "adjacent", "Co-located at back-left corner"),
    # Back of house
    Edge("Backyard", "Back Alleyway", "adjacent", "Along back wall to right corridor"),
    Edge("Backyard", "Garage", "adjacent", "Walk back toward detached garage"),
    Edge("Garage", "Back Gate", "overlap", "Garage left side / service road"),
    Edge("Garage", "Back Alleyway", "external", "Both see the right neighbor"),
    # Interior
    Edge("Front Door", "Entryway", "adjacent", "Entering through front door"),
    Edge("Entryway", "Front Entrance", "overlap", "Front door area from floor and living room"),
    Edge("Back Entrance", "Backyard", "adjacent", "Sliding door to backyard"),
    Edge("Front Entrance", "Back Entrance", "adjacent", "Through the house"),
]

CHANGES: List[CameraChange] = [
    CameraChange("Backyard", None, "hardware_swap", "Serial changed late 2024 (~1 month offline)"),
    CameraChange("Front Yard", date(2025, 4, 5), "hardware_swap", "Serial changed"),
    CameraChange("Front Yard", None, "hardware_swap", "Serial changed late 2025 (~6 weeks offline)"),
    CameraChange("Garage", date(2025, 9, 25), "hardware_swap", "Garage and Balcony swapped hardware"),
    CameraChange(
        "Balcony",
        date(2026, 11, 9),
        "reposition",
        "Re-aimed at front gate; detected from data (Front Yard co-trigger 0% -> 80%)",
    ),
]


@dataclass(frozen=True)
class ActivityType:
    """
    A named pattern over an episode's cameras (ordered by first trigger).

    An episode matches when all conditions hold:
      sequence     cameras appear in this order (not necessarily contiguous)
      require_all  every one of these cameras appears (any order)
      exclude      none of these cameras appear
      min/max_cameras  bounds on the number of distinct cameras
    """

    name: str
    sequence: Tuple[str, ...] = ()
    require_all: Tuple[str, ...] = ()
    exclude: Tuple[str, ...] = ()
    min_cameras: int = 1
    max_cameras: int = 99
    description: str = ""

    def matches(self, cameras: List[str]) -> bool:
        n = len(cameras)
        if n < self.min_cameras or n > self.max_cameras:
            return False
        present = set(cameras)
        if any(c not in present for c in self.require_all):
            return False
        if any(c in present for c in self.exclude):
            return False
        it = iter(cameras)
        return all(c in it for c in self.sequence)


# Activity types used to label episodes and to filter stories (`activity:`
# block in analysis_config.yaml). Order cameras by first trigger.
_ACTIVITY_LIST: List[ActivityType] = [
    # Walking routes around the house
    ActivityType(
        "front -> back (left corridor)",
        ("Front Door", "Gateway", "Backyard"),
        description="Walk from the front door down the left corridor into the backyard",
    ),
    ActivityType(
        "back -> front (left corridor)",
        ("Backyard", "Gateway", "Front Door"),
        description="Walk from the backyard up the left corridor to the front door",
    ),
    ActivityType(
        "street -> front door",
        ("Front Yard", "Walkway", "Front Door"),
        description="Approach from the front gate to the front door (visitors, deliveries)",
    ),
    ActivityType(
        "front door -> street",
        ("Front Door", "Walkway", "Front Yard"),
        description="Leave from the front door toward the front gate",
    ),
    ActivityType(
        "backyard -> back gate",
        ("Backyard", "Back Gate"),
        description="Walk from the backyard past the garage to the back gate",
    ),
    ActivityType(
        "back gate -> backyard",
        ("Back Gate", "Backyard"),
        description="Come in through the back gate into the backyard",
    ),
    ActivityType(
        "backyard -> right corridor",
        ("Backyard", "Back Alleyway"),
        description="Into the right corridor (dead end: outdoor shower, water hose)",
    ),
    ActivityType(
        "right corridor -> backyard",
        ("Back Alleyway", "Backyard"),
        description="Back from the right corridor into the backyard",
    ),
    ActivityType(
        "sliding door -> backyard",
        ("Back Entrance", "Backyard"),
        description="Out through the family-room sliding door (interior camera armed)",
    ),
    ActivityType(
        "backyard -> sliding door",
        ("Backyard", "Back Entrance"),
        description="In through the family-room sliding door (interior camera armed)",
    ),
    ActivityType(
        "enter front door",
        ("Front Door", "Entryway"),
        description="Entering through the front door (interior cameras armed)",
    ),
    ActivityType(
        "exit front door",
        ("Entryway", "Front Door"),
        description="Leaving through the front door (interior cameras armed)",
    ),
    # Area activity (not a walk across the property)
    ActivityType(
        "front yard crossing",
        require_all=("Front Yard", "Corner Junction"),
        description="Movement in the front yard seen from both front corners",
    ),
    ActivityType(
        "front gate / street",
        require_all=("Front Yard", "Balcony"),
        exclude=("Walkway", "Front Door"),
        description="Activity at the front gate or street that does not continue to the door",
    ),
    ActivityType(
        "service road",
        require_all=("Garage", "Back Gate"),
        exclude=("Backyard", "Back Alleyway"),
        description="Garage driveway / back service road (vehicles, trash pickup, passers-by)",
    ),
    ActivityType(
        "right neighbor (Back Alleyway only)",
        require_all=("Back Alleyway",),
        max_cameras=1,
        description="Back Alleyway alone: mostly the right neighbor's backyard",
    ),
    ActivityType(
        "right neighbor (Garage + Back Alleyway)",
        require_all=("Garage", "Back Alleyway"),
        exclude=("Backyard",),
        description="Right neighbor activity seen by both Garage and Back Alleyway",
    ),
]
ACTIVITY_TYPES: Dict[str, ActivityType] = {a.name: a for a in _ACTIVITY_LIST}


def label_activities(cameras: List[str]) -> List[str]:
    """Names of all activity types an episode (cameras in first-trigger order) matches."""
    return [a.name for a in _ACTIVITY_LIST if a.matches(cameras)]


def edge_lookup() -> Dict[Tuple[str, str], Edge]:
    """Undirected lookup: (a, b) and (b, a) both map to the edge."""
    out: Dict[Tuple[str, str], Edge] = {}
    for e in EDGES:
        out[(e.a, e.b)] = e
        out[(e.b, e.a)] = e
    return out


def neighbors(camera: str, kinds: Tuple[str, ...] = ("overlap", "adjacent")) -> List[str]:
    """Cameras connected to `camera` by an edge of one of `kinds`."""
    out = []
    for e in EDGES:
        if e.kind not in kinds:
            continue
        if e.a == camera:
            out.append(e.b)
        elif e.b == camera:
            out.append(e.a)
    return out
