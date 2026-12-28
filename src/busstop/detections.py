"""Detections and their on-disk cache.

Running the network is the slow part, and everything after it is cheap. So the
network runs once per video and its output is stored; tracking, counting and
evaluation then replay that file. The cache holds boxes, outlines and colour
histograms, never pixels.
"""

from __future__ import annotations

import gzip
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

PERSON, BICYCLE, CAR, MOTORCYCLE, BUS, TRUCK = 0, 1, 2, 3, 5, 7
CLASS_NAMES = {
    PERSON: "person",
    BICYCLE: "bicycle",
    CAR: "car",
    MOTORCYCLE: "motorcycle",
    BUS: "bus",
    TRUCK: "truck",
}
#: COCO models label a city bus "truck" now and then, so both count as one.
LARGE_VEHICLES = (BUS, TRUCK)
#: Hue x saturation, then brightness. See appearance.py.
COLOUR_BINS = 12 * 8 + 8
COLOUR_STEPS = 200  # precision kept in the cache


@dataclass(slots=True)
class Detection:
    cls: int
    score: float
    box: np.ndarray  # x1, y1, x2, y2 in pixels
    polygon: np.ndarray  # (n, 2) outline of the mask, in pixels
    colour: np.ndarray | None = None  # appearance histogram, people only

    @property
    def height(self) -> float:
        return float(self.box[3] - self.box[1])


@dataclass(slots=True)
class DetectionCache:
    width: int
    height: int
    fps: float
    start_s: float  # time of the first frame, in seconds of the original recording
    frames: list[list[Detection]]  # the whole picture
    close_frames: list[list[Detection]] | None = None  # the enlarged region, people only
    source: dict[str, Any] = field(default_factory=dict)

    def time_of(self, frame: int) -> float:
        return self.start_s + frame / self.fps

    def seen(self, *, close_up: bool) -> list[list[Detection]]:
        """Detections per frame, with or without the second look."""
        if not close_up:
            return self.frames
        if self.close_frames is None:
            raise ValueError("this cache was made without a close-up; run `busstop detect` again")
        return [merge(w, c) for w, c in zip(self.frames, self.close_frames, strict=True)]

    def save(self, path: Path) -> None:
        payload = {
            "width": self.width,
            "height": self.height,
            "fps": self.fps,
            "start_s": self.start_s,
            "source": self.source,
            "frames": _encode_all(self.frames),
            "close_frames": None if self.close_frames is None else _encode_all(self.close_frames),
        }
        path.parent.mkdir(parents=True, exist_ok=True)
        # mtime=0 keeps the file byte-identical between runs.
        raw = json.dumps(payload, separators=(",", ":")).encode()
        path.write_bytes(gzip.compress(raw, compresslevel=9, mtime=0))

    @classmethod
    def load(cls, path: Path) -> DetectionCache:
        payload = json.loads(gzip.decompress(path.read_bytes()))
        return cls(
            width=payload["width"],
            height=payload["height"],
            fps=payload["fps"],
            start_s=payload["start_s"],
            source=payload["source"],
            frames=_decode_all(payload["frames"]),
            close_frames=payload["close_frames"] and _decode_all(payload["close_frames"]),
        )


def _encode_all(frames: list[list[Detection]]) -> list[Any]:
    return [[_encode(d) for d in frame] for frame in frames]


def _decode_all(frames: list[Any]) -> list[list[Detection]]:
    return [[_decode(d) for d in frame] for frame in frames]


def _histogram(pairs: list[int]) -> np.ndarray:
    hist = np.zeros(COLOUR_BINS, dtype=np.float32)
    hist[pairs[::2]] = np.asarray(pairs[1::2], dtype=np.float32) / COLOUR_STEPS
    return hist


def _steps(polygon: np.ndarray) -> list[int]:
    """First corner, then the step from each corner to the next. Small numbers compress better."""
    corners = np.round(polygon).astype(int).reshape(-1, 2)
    steps = np.diff(corners, axis=0, prepend=np.zeros((1, 2), int))
    return [int(v) for v in steps.ravel()]


def _encode(d: Detection) -> list[Any]:
    colour = None
    if d.colour is not None:  # mostly zeros: keep [position, value, position, value...]
        values = np.round(d.colour * COLOUR_STEPS).astype(int)
        colour = [int(v) for i in np.flatnonzero(values) for v in (i, values[i])]
    return [
        d.cls,
        round(d.score, 3),
        [round(float(v), 1) for v in d.box],
        _steps(d.polygon),
        colour,
    ]


def _decode(raw: list[Any]) -> Detection:
    cls, score, box, polygon, colour = raw
    return Detection(
        cls=cls,
        score=score,
        box=np.asarray(box, dtype=np.float64),
        polygon=np.cumsum(np.asarray(polygon, dtype=np.int32).reshape(-1, 2), axis=0),
        colour=None if colour is None else _histogram(colour),
    )


def share_inside(a: np.ndarray, b: np.ndarray) -> float:
    """Share of the smaller box that lies inside the other."""
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    if w <= 0 or h <= 0:
        return 0.0
    area = min((a[2] - a[0]) * (a[3] - a[1]), (b[2] - b[0]) * (b[3] - b[1]))
    return float(w * h / max(area, 1e-9))


def merge(wide: list[Detection], close: list[Detection]) -> list[Detection]:
    """Add what the close-up found and the wide view missed.

    When both saw the same person the wide view wins, unless the close-up is surer
    and shows as much of the body: its edges can cut someone in half.
    """
    merged = list(wide)
    for d in close:
        same = [
            i for i, w in enumerate(merged) if w.cls == PERSON and share_inside(d.box, w.box) > 0.5
        ]
        if not same:
            merged.append(d)
            continue
        best = max(same, key=lambda i: merged[i].score)
        if d.score > merged[best].score and d.height >= 0.9 * merged[best].height:
            merged[best] = d
    return merged
