"""A deliberately simple appearance descriptor: the colours a person is wearing.

Hue/saturation and brightness histograms are taken only from the pixels inside
the person's mask, so the pavement behind them does not leak in.
"""

from __future__ import annotations

import cv2
import numpy as np

HUE_BINS, SATURATION_BINS, VALUE_BINS = 12, 8, 8
MIN_MASK_PIXELS = 150


def describe(frame: np.ndarray, polygon: np.ndarray, box: np.ndarray) -> np.ndarray | None:
    """Colour histogram of the masked person, or None when there is too little to go on."""
    x1, y1 = max(int(box[0]), 0), max(int(box[1]), 0)
    x2 = min(int(box[2]) + 1, frame.shape[1])
    y2 = min(int(box[3]) + 1, frame.shape[0])
    if x2 - x1 < 4 or y2 - y1 < 4 or len(polygon) < 3:
        return None
    mask = np.zeros((y2 - y1, x2 - x1), np.uint8)
    cv2.fillPoly(mask, [np.asarray(polygon, np.int32) - (x1, y1)], 1)
    if int(mask.sum()) < MIN_MASK_PIXELS:
        return None
    hsv = cv2.cvtColor(frame[y1:y2, x1:x2], cv2.COLOR_BGR2HSV)
    hue_sat = cv2.calcHist([hsv], [0, 1], mask, [HUE_BINS, SATURATION_BINS], [0, 180, 0, 256])
    value = cv2.calcHist([hsv], [2], mask, [VALUE_BINS], [0, 256])
    hist = np.concatenate([hue_sat.ravel() / hue_sat.sum(), value.ravel() / value.sum()])
    return np.asarray(hist, dtype=np.float32)


def distance(a: np.ndarray, b: np.ndarray) -> float:
    """Bhattacharyya distance: 0 for identical colours, 1 for nothing in common."""
    norm = float(np.sqrt(a.sum() * b.sum()))
    if norm == 0:
        return 1.0
    overlap = float(np.sqrt(a * b).sum()) / norm
    return float(np.sqrt(max(0.0, 1.0 - overlap)))
