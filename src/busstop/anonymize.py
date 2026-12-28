"""Turn the private recording into a clip that can be published.

Everything is blurred before anything is drawn on top, and the output carries no
metadata. What gets hidden:

* the head of every person the network saw, even at very low confidence, held for
  a few frames either side so a missed detection does not uncover a face;
* every vehicle except the bus, whole, which takes care of plates, drivers and
  company names;
* the front of the bus: line number, driver, logos and plate;
* the shop fronts and the number of the stop.
"""

from __future__ import annotations

import subprocess
import tomllib
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from .config import Scene
from .detections import LARGE_VEHICLES, PERSON, Detection, DetectionCache
from .tracking import ByteTracker, TrackerConfig

HOLD_FRAMES = 2
HOLD_VEHICLES = 3
MAX_GAP_FRAMES = 45


@dataclass(frozen=True, slots=True)
class Privacy:
    crop: tuple[int, int, int, int]
    output: tuple[int, int]
    facade: np.ndarray
    signs: list[np.ndarray]
    bus_front: float
    bus_length: float
    bus_slope: float

    @property
    def scale(self) -> float:
        return self.output[0] / (self.crop[2] - self.crop[0])

    def to_output(self, points: np.ndarray) -> np.ndarray:
        moved: np.ndarray = (np.asarray(points, np.float64) - self.crop[:2]) * self.scale
        return moved


def load_privacy(path: Path) -> Privacy:
    with path.open("rb") as fh:
        raw = tomllib.load(fh)["privacy"]
    x1, y1, x2, y2 = raw["crop"]
    w, h = raw["output"]
    if abs((x2 - x1) / (y2 - y1) - w / h) > 0.01:
        raise ValueError("the crop and the output must have the same proportions")
    return Privacy(
        crop=(x1, y1, x2, y2),
        output=(w, h),
        facade=np.asarray(raw["facade"], np.int32),
        signs=[np.asarray(s) for s in raw["signs"]],
        bus_front=raw["bus_front"],
        bus_length=raw["bus_length"],
        bus_slope=raw["bus_slope"],
    )


def anonymize(
    video: Path,
    output: Path,
    cache: DetectionCache,
    scene: Scene,
    privacy: Privacy,
    *,
    fps: float = 15.0,
    crf: int = 30,
) -> None:
    heads = head_boxes(cache)
    width, height = privacy.output
    capture = cv2.VideoCapture(str(video))
    encoder = subprocess.Popen(
        [
            "ffmpeg", "-v", "error", "-y",
            "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{width}x{height}",
            "-r", str(cache.fps), "-i", "-",
            "-an", "-vf", f"hqdn3d=3:2:6:4,fps={fps:g}",
            "-c:v", "libx264", "-preset", "veryfast", "-crf", str(crf),
            "-g", str(round(fps)), "-pix_fmt", "yuv420p", "-movflags", "+faststart",
            "-map_metadata", "-1", str(output),
        ],
        stdin=subprocess.PIPE,
    )  # fmt: skip
    assert encoder.stdin is not None
    for i in range(len(cache.frames)):
        ok, frame = capture.read()
        if not ok:
            raise RuntimeError(f"the video ends at frame {i}, but the cache does not")
        encoder.stdin.write(
            frame_for_release(frame, nearby(cache, i), heads[i], scene, privacy).tobytes()
        )
    capture.release()
    encoder.stdin.close()
    if encoder.wait() != 0:
        raise RuntimeError("ffmpeg could not write the clip")


def frame_for_release(
    frame: np.ndarray,
    detections: list[Detection],
    heads: list[np.ndarray],
    scene: Scene,
    privacy: Privacy,
) -> np.ndarray:
    """Crop, shrink and blur one frame."""
    x1, y1, x2, y2 = privacy.crop
    width, height = privacy.output
    small = cv2.resize(frame[y1:y2, x1:x2], (width, height), interpolation=cv2.INTER_AREA)
    mask: np.ndarray = np.zeros((height, width), np.uint8)
    for d in detections:
        if d.cls == PERSON or len(d.polygon) < 3:
            continue
        if _is_bus(d.polygon, d.cls, scene):
            _hide_bus_front(mask, d, frame.shape[1], privacy)
        elif not (d.cls in LARGE_VEHICLES and _on_pavement(d.polygon, scene)):
            # (A "bus" on the pavement is the shelter. Nothing private about it.)
            cv2.fillPoly(mask, [_corners(privacy, _whole_vehicle(d))], 255)
    for sign in privacy.signs:
        (left, top), (right, bottom) = _corners(privacy, sign.reshape(2, 2)).tolist()
        cv2.rectangle(mask, (left, top), (right, bottom), 255, -1)
    mask = cv2.dilate(mask, np.ones((7, 7), np.uint8))
    for box in heads:
        (cx, cy), (rx, ry) = _head(box)
        centre = _corners(privacy, np.array([cx, cy]))
        axes = (round(rx * privacy.scale), round(ry * privacy.scale))
        cv2.ellipse(mask, centre.tolist(), axes, 0, 0, 360, 255, -1)
    facade: np.ndarray = np.zeros_like(mask)
    cv2.fillPoly(facade, [_corners(privacy, privacy.facade)], 255)
    return _blur(_blur(small, mask, 6), facade, 14)


def nearby(cache: DetectionCache, frame: int) -> list[Detection]:
    """Detections of this frame, plus vehicles seen just before or after.

    A car the network misses for a moment stays covered.
    """
    first, last = max(0, frame - HOLD_VEHICLES), min(len(cache.frames), frame + HOLD_VEHICLES + 1)
    others = [
        d
        for k in range(first, last)
        if k != frame
        for d in cache.frames[k]
        if d.cls not in (PERSON, *LARGE_VEHICLES)
    ]
    return cache.frames[frame] + others


def _whole_vehicle(d: Detection) -> np.ndarray:
    """A lamp post can split a car in two and leave its front out of the outline."""
    x1, y1, x2, y2 = d.box
    width = np.ptp(d.polygon[:, 0])
    if width < 0.93 * (x2 - x1):
        return np.array([[x1, y1], [x2, y1], [x2, y2], [x1, y2]])
    return cv2.convexHull(d.polygon.astype(np.int32)).reshape(-1, 2)


def _hide_bus_front(mask: np.ndarray, bus: Detection, frame_width: int, privacy: Privacy) -> None:
    """Hide the front of the bus, also when a lamp post made the network miss it.

    The bus has a known length, so if its rear is in view we know where it begins.
    """
    x1, x2 = float(bus.box[0]), float(bus.box[2])
    missing = 0.0
    if x2 < frame_width - 5:
        missing = min(200.0, max(0.0, x1 - (x2 - privacy.bus_length)))
    edge = x1 - missing + privacy.bus_front * privacy.bus_length
    front = np.zeros_like(mask)
    steps = max(1, round(missing / 30))
    for k in range(steps + 1):
        shift = missing * k / steps
        moved = bus.polygon + np.array([-shift, shift * privacy.bus_slope])
        cv2.fillPoly(front, [_corners(privacy, moved)], 255)
    front[:, max(0, int(_corners(privacy, np.array([edge, 0]))[0])) :] = 0
    np.maximum(mask, front, out=mask)


def _corners(privacy: Privacy, points: np.ndarray) -> np.ndarray:
    corners: np.ndarray = np.round(privacy.to_output(points)).astype(np.int32)
    return corners


def head_boxes(cache: DetectionCache) -> list[list[np.ndarray]]:
    """Person boxes per frame, filling the gaps where the network blinked."""
    everything = cache.seen(close_up=cache.close_frames is not None)
    n = len(everything)
    found: list[list[np.ndarray]] = [
        [d.box for d in frame if d.cls == PERSON] for frame in everything
    ]
    tracker = ByteTracker(TrackerConfig(0.2, 0.05, 0.2, 0.9, MAX_GAP_FRAMES / cache.fps), cache.fps)
    last: dict[int, tuple[int, np.ndarray]] = {}
    for i, frame in enumerate(everything):
        for track in tracker.update([d for d in frame if d.cls == PERSON]):
            box = track.detection.box
            if track.id in last:
                j, previous = last[track.id]
                for k in range(j + 1, i):
                    w = (k - j) / (i - j)
                    found[k].append(previous * (1 - w) + box * w)
            last[track.id] = (i, box)
    return [
        [b for k in range(max(0, i - HOLD_FRAMES), min(n, i + HOLD_FRAMES + 1)) for b in found[k]]
        for i in range(n)
    ]


def _head(box: np.ndarray) -> tuple[tuple[float, float], tuple[float, float]]:
    """Centre and radii of an ellipse that covers the head, with room to spare."""
    x1, y1, x2, y2 = box
    size = max(15.0, 0.15 * (y2 - y1))
    return ((x1 + x2) / 2, y1 + 0.6 * size), (max(0.5 * (x2 - x1), 0.85 * size), 1.05 * size)


def _is_bus(polygon: np.ndarray, cls: int, scene: Scene) -> bool:
    return cls in LARGE_VEHICLES and cv2.contourArea(polygon) >= scene.rules.bus_min_area


def _on_pavement(polygon: np.ndarray, scene: Scene) -> bool:
    """Is its centre above the kerb? Then it is the shelter, not a vehicle."""
    x, y = polygon.mean(axis=0)
    (x1, y1), (x2, y2) = scene.bay[:2]
    return bool(x1 <= x <= x2 and y < np.interp(x, [x1, x2], [y1, y2]) - 30)


def _blur(image: np.ndarray, mask: np.ndarray, strength: int) -> np.ndarray:
    """Blur under the mask, with a soft edge outside it that uncovers nothing."""
    height, width = mask.shape
    tiny = cv2.resize(image, (width // strength, height // strength), interpolation=cv2.INTER_AREA)
    tiny = cv2.GaussianBlur(tiny, (0, 0), 1.0)
    soft = cv2.resize(tiny, (width, height), interpolation=cv2.INTER_CUBIC)
    alpha = cv2.max(cv2.GaussianBlur(cv2.dilate(mask, np.ones((5, 5), np.uint8)), (7, 7), 0), mask)
    a = alpha.astype(np.float32)[..., None] / 255
    mixed: np.ndarray = (image * (1 - a) + soft * a).astype(np.uint8)
    return mixed
