"""Scene configuration, read from a TOML file."""

from __future__ import annotations

import tomllib
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np

from .tracking import TrackerConfig


@dataclass(frozen=True, slots=True)
class Rules:
    enter_s: float
    leave_outside_s: float
    leave_unseen_s: float
    bay_covered: float
    bay_clear: float
    bay_hold_s: float
    bus_min_area: int
    bus_still_px_s: float
    duplicate_overlap: float
    duplicate_max_score: float
    passenger_overlap: float
    complete_legs: bool
    fragment_min_score: float
    reid: bool
    reid_distance: float
    reid_distance_long: float
    reid_short_s: float
    reid_speed_px_s: float
    reid_memory_s: float


@dataclass(frozen=True, slots=True)
class Scene:
    waiting: np.ndarray
    bay: np.ndarray
    height_slope: float
    height_base: float
    tracker: TrackerConfig
    rules: Rules
    close_up: tuple[int, int, int, int] | None = None

    def expected_height(self, top: float) -> float:
        return self.height_slope * top + self.height_base

    def with_rules(self, **changes: Any) -> Scene:
        return replace(self, rules=replace(self.rules, **changes))


def load_scene(path: Path) -> Scene:
    with path.open("rb") as fh:
        raw = tomllib.load(fh)
    scene = Scene(
        waiting=np.asarray(raw["zones"]["waiting"], np.int32),
        bay=np.asarray(raw["zones"]["bay"], np.int32),
        height_slope=float(raw["person"]["height_slope"]),
        height_base=float(raw["person"]["height_base"]),
        tracker=TrackerConfig(**raw["tracker"]),
        rules=Rules(**raw["rules"]),
        close_up=tuple(raw["detector"]["close_up"]) if "detector" in raw else None,
    )
    if scene.rules.bay_clear >= scene.rules.bay_covered:
        raise ValueError("bay_clear must be lower than bay_covered")
    return scene
