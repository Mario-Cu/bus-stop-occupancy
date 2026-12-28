"""Run YOLO26 instance segmentation over a video and cache the result."""

from __future__ import annotations

import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from . import appearance
from .detections import CLASS_NAMES, PERSON, Detection, DetectionCache

CLOSE_UP_SIZE = (608, 1280)


def detect_video(
    video: Path,
    *,
    model: str = "yolo26s-seg.pt",
    image_size: tuple[int, int] = (736, 1280),
    min_score: float = 0.1,
    close_up: tuple[int, int, int, int] | None = None,
    start_s: float = 0.0,
    max_frames: int | None = None,
    progress: Callable[[int, int, float], None] | None = None,
) -> DetectionCache:
    """Detect people and vehicles in every frame.

    `min_score` stays low on purpose. A head showing above the roof of a bus is a
    weak detection, and the tracker can only use it if it gets that far.

    `close_up` is a region (x1, y1, x2, y2) to look at a second time, enlarged. It
    finds people of whom only the head is visible.
    """
    try:
        from ultralytics import YOLO  # type: ignore[attr-defined,unused-ignore]
    except ImportError as exc:  # pragma: no cover
        raise SystemExit("Detection needs the extra: pip install 'busstop[detect]'") from exc

    network = YOLO(model, task="segment")
    capture = cv2.VideoCapture(str(video))
    if not capture.isOpened():
        raise FileNotFoundError(video)
    fps = capture.get(cv2.CAP_PROP_FPS)
    total = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    if max_frames is not None:
        total = min(total, max_frames)

    frames: list[list[Detection]] = []
    close_frames: list[list[Detection]] = []
    size = (0, 0)
    began = time.perf_counter()
    while len(frames) < total:
        ok, frame = capture.read()
        if not ok:
            break
        size = (frame.shape[1], frame.shape[0])
        frames.append(look(network, frame, image_size, min_score))
        if close_up is not None:
            close_frames.append(look(network, frame, CLOSE_UP_SIZE, min_score, close_up))
        if progress and len(frames) % 50 == 0:
            progress(len(frames), total, time.perf_counter() - began)
    capture.release()

    return DetectionCache(
        width=size[0],
        height=size[1],
        fps=fps,
        start_s=start_s,
        frames=frames,
        close_frames=close_frames or None,
        source={
            "model": Path(model).stem.replace("_openvino_model", ""),
            "image_size": list(image_size),
            "min_score": min_score,
            "close_up": None if close_up is None else list(close_up),
        },
    )


def look(
    network: Any,
    frame: np.ndarray,
    image_size: tuple[int, int],
    min_score: float,
    region: tuple[int, int, int, int] | None = None,
) -> list[Detection]:
    """One pass of the network over the frame, or over an enlarged region of it."""
    x, y = 0, 0
    view = frame
    if region is not None:
        x, y = region[:2]
        view = frame[y : region[3], x : region[2]]
    # In the close-up only people matter; vehicles there are cut by its edges.
    classes = list(CLASS_NAMES) if region is None else [PERSON]
    results: Any = network.predict(
        view, imgsz=image_size, conf=min_score, classes=classes, verbose=False
    )
    result = results[0]
    if result.boxes is None or len(result.boxes) == 0:
        return []
    outlines = result.masks.xy if result.masks is not None else [[]] * len(result.boxes)
    detections = []
    for cls, score, box, outline in zip(
        result.boxes.cls.int().tolist(),
        result.boxes.conf.tolist(),
        result.boxes.xyxy.cpu().numpy().astype(np.float64),
        outlines,
        strict=True,
    ):
        box += np.array([x, y, x, y])
        polygon = np.round(np.asarray(outline)).astype(np.int32).reshape(-1, 2)
        polygon = main_outline(polygon + np.array([x, y], np.int32))
        colour = appearance.describe(frame, polygon, box) if cls == PERSON else None
        detections.append(Detection(cls, float(score), box, polygon, colour))
    return detections


def main_outline(polygon: np.ndarray) -> np.ndarray:
    """Outline of the largest piece of a mask.

    The network joins separate pieces of one mask with thin lines: a bus, a corner of
    the shelter and a passing car end up as a single shape. Opening cuts the lines.
    """
    if len(polygon) < 3:
        return polygon
    corner = polygon.min(axis=0) - 2
    width, height = polygon.max(axis=0) - corner + 3
    canvas = np.zeros((int(height), int(width)), np.uint8)
    cv2.fillPoly(canvas, [(polygon - corner).astype(np.int32)], 1)
    kernel = 9 if min(width, height) > 150 else 3
    opened = cv2.morphologyEx(canvas, cv2.MORPH_OPEN, np.ones((kernel, kernel), np.uint8))
    pieces, _ = cv2.findContours(opened, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not pieces:
        return polygon
    largest = max(pieces, key=cv2.contourArea)
    outline: np.ndarray = cv2.approxPolyDP(largest, 1.5, True).reshape(-1, 2) + corner
    return outline.astype(np.int32)
