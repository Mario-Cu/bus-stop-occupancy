"""Write what the web demo needs: outlines, feet and counts, in clip coordinates."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from .anonymize import Privacy
from .detections import DetectionCache
from .evaluate import load_labels
from .occupancy import Result

#: Shown as a list under the demo.
MOMENTS = [
    {
        "t": 31.5,
        "title": "The driver is not waiting",
        "text": "The network sees a person behind the windscreen. Anyone inside the outline "
        "of the bus is left out of the count.",
    },
    {
        "t": 62,
        "title": "Only heads above the roof",
        "text": "Their legs are hidden, so the program works out where their feet must be "
        "from how tall a person looks at that spot.",
    },
    {
        "t": 86,
        "title": "The same three people",
        "text": "They were out of sight for up to 50 seconds and keep their numbers, "
        "because they are recognised by the colours they wear.",
    },
]


def export(
    result: Result,
    cache: DetectionCache,
    privacy: Privacy,
    output: Path,
    *,
    step: int = 2,
    labels: Path = Path("data/labels.csv"),
) -> int:
    """Every `step`-th frame. Returns the size of the file."""
    numbers = _friendly_numbers(result)
    width, height = privacy.output
    frames: list[dict[str, Any]] = []
    for state in result.frames[::step]:
        people = []
        for p in state.people:
            x1, y1, x2, y2 = _box(privacy, p.box)
            if x2 < 0 or y2 < 0 or x1 > width or y1 > height:
                continue
            who = result.identity(p.id)
            foot = privacy.to_output(np.array(p.foot)).round(1).tolist()
            people.append(
                [numbers.get(who, 0), who, int(p.counted), [x1, y1, x2, y2], foot,
                 _outline(privacy, p.polygon, 0.8), int(p.can_start)]
            )  # fmt: skip
        frame: dict[str, Any] = {"n": state.occupancy, "p": people}
        if state.bus is not None:
            frame["b"] = _outline(privacy, state.bus.polygon, 1.5)
        if state.bus_at_stop:
            frame["s"] = 1
        frames.append(frame)

    rules = result.scene.rules
    data = {
        "start": cache.start_s,
        "fps": cache.fps / step,
        "size": [width, height],
        "zone": privacy.to_output(result.scene.waiting).round(1).tolist(),
        "rules": {
            "enter": rules.enter_s,
            "leaveOutside": rules.leave_outside_s,
            "leaveUnseen": rules.leave_unseen_s,
        },
        "buses": [
            {"arrives": b.arrives, "stops": b.stops, "departs": b.departs, "clears": b.clears}
            for b in result.buses
        ],
        "recognised": [[round(t, 2), numbers.get(pid, 0)] for t, pid, _ in result.recognised],
        "waits": {
            numbers[v.person]: [round(v.entered, 1), round(v.left, 1)]
            for v in result.visits
            if v.person in numbers
        },
        "labels": [
            [label.t, label.people, int(label.view_blocked)] for label in load_labels(labels)
        ],
        "moments": MOMENTS,
        "frames": frames,
    }
    text = json.dumps(data, separators=(",", ":"))
    output.write_text(text)
    return len(text)


def _friendly_numbers(result: Result) -> dict[int, int]:
    """Number people 1, 2, 3... in the order they started waiting."""
    numbers: dict[int, int] = {}
    for visit in result.visits:
        numbers.setdefault(visit.person, len(numbers) + 1)
    return numbers


def _box(privacy: Privacy, box: np.ndarray) -> list[int]:
    corners = privacy.to_output(np.asarray(box).reshape(2, 2)).ravel()
    return [int(v) for v in np.round(corners)]


def _outline(privacy: Privacy, polygon: np.ndarray, tolerance: float) -> list[int]:
    if len(polygon) < 3:
        return []
    points = privacy.to_output(polygon).astype(np.float32).reshape(-1, 1, 2)
    return [int(v) for v in np.round(cv2.approxPolyDP(points, tolerance, True)).ravel()]
