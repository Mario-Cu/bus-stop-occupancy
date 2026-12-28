"""A tiny synthetic street, so the rules can be tested without any real footage."""

from __future__ import annotations

import numpy as np

from busstop.config import Rules, Scene
from busstop.detections import BUS, COLOUR_BINS, PERSON, Detection, DetectionCache
from busstop.tracking import TrackerConfig

FPS = 10.0
SIZE = (800, 600)
RED, BLUE = np.eye(COLOUR_BINS, dtype=np.float32)[:2]


def scene(**changes: object) -> Scene:
    rules = Rules(
        enter_s=0.5, leave_outside_s=0.3, leave_unseen_s=1.0,
        bay_covered=0.4, bay_clear=0.2, bay_hold_s=1.0,
        bus_min_area=20_000, bus_still_px_s=12.0,
        duplicate_overlap=0.6, duplicate_max_score=0.5, passenger_overlap=0.8,
        complete_legs=True, fragment_min_score=0.4,
        reid=True, reid_distance=0.3, reid_distance_long=0.2, reid_short_s=5.0,
        reid_speed_px_s=80.0, reid_memory_s=120.0,
    )  # fmt: skip
    base = Scene(
        waiting=np.array([[100, 200], [700, 200], [700, 350], [100, 350]], np.int32),
        bay=np.array([[100, 360], [700, 360], [700, 500], [100, 500]], np.int32),
        height_slope=0.0,
        height_base=90.0,
        tracker=TrackerConfig(),
        rules=rules,
    )
    return base.with_rules(**changes)


def person(
    x: float,
    foot: float,
    *,
    score: float = 0.8,
    height: float = 90.0,
    colour: np.ndarray | None = None,
) -> Detection:
    box = np.array([x - 20, foot - height, x + 20, foot], dtype=np.float64)
    return Detection(PERSON, score, box, corners(box), colour)


def bus(x1: float, x2: float, *, top: float = 260, bottom: float = 500) -> Detection:
    box = np.array([x1, top, x2, bottom], dtype=np.float64)
    return Detection(BUS, 0.9, box, corners(box))


def corners(box: np.ndarray) -> np.ndarray:
    x1, y1, x2, y2 = np.round(box).astype(int)
    return np.array([[x1, y1], [x2, y1], [x2, y2], [x1, y2]], np.int32)


def video(frames: list[list[Detection]]) -> DetectionCache:
    return DetectionCache(*SIZE, FPS, 0.0, frames)
