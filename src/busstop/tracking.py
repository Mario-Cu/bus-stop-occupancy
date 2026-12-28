"""ByteTrack in plain NumPy.

Reimplementation of Zhang et al., "ByteTrack: Multi-Object Tracking by Associating
Every Detection Box" (ECCV 2022), with the defaults Ultralytics ships. Having it
here means the cached detections can be tracked again without installing PyTorch.

The idea: match confident detections first, then give the weak ones a second
chance against the tracks that are still unmatched. A half-hidden person is a weak
detection, so dropping those early loses exactly the people that matter.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from scipy.optimize import linear_sum_assignment

from .detections import Detection


@dataclass(frozen=True, slots=True)
class TrackerConfig:
    high_score: float = 0.25  # first association
    low_score: float = 0.10  # second association
    new_track_score: float = 0.25  # a track can only start above this
    match_cost: float = 0.80  # maximum 1 - IoU * score
    lost_seconds: float = 1.0  # how long a lost track can still be recovered


class _Kalman:
    """Constant-velocity filter over (centre x, centre y, aspect ratio, height)."""

    _F = np.eye(8) + np.eye(8, k=4)
    _H = np.eye(4, 8)
    _POS, _VEL = 1 / 20, 1 / 160

    def __init__(self, z: np.ndarray) -> None:
        h = z[3]
        self.x = np.r_[z, np.zeros(4)]
        p, v = 2 * self._POS * h, 10 * self._VEL * h
        self.P = np.diag(np.square([p, p, 1e-2, p, v, v, 1e-5, v]))

    def predict(self, *, freeze_height: bool) -> None:
        if freeze_height:
            self.x[7] = 0
        h = self.x[3]
        p, v = self._POS * h, self._VEL * h
        q = np.diag(np.square([p, p, 1e-2, p, v, v, 1e-5, v]))
        self.x = self._F @ self.x
        self.P = self._F @ self.P @ self._F.T + q

    def update(self, z: np.ndarray) -> None:
        p = self._POS * self.x[3]
        r = np.diag(np.square([p, p, 1e-1, p]))
        s = self._H @ self.P @ self._H.T + r
        gain = np.linalg.solve(s, self._H @ self.P).T
        self.x = self.x + gain @ (z - self._H @ self.x)
        self.P = self.P - gain @ s @ gain.T


class Track:
    __slots__ = ("confirmed", "detection", "filter", "id", "last_frame", "lost", "start_frame")

    def __init__(self, detection: Detection, frame: int) -> None:
        self.id = 0
        self.filter = _Kalman(_to_xyah(detection.box))
        self.detection = detection
        self.start_frame = self.last_frame = frame
        self.confirmed = False
        self.lost = False

    @property
    def box(self) -> np.ndarray:
        cx, cy, aspect, h = self.filter.x[:4]
        w = aspect * h
        return np.array([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2])

    def match(self, detection: Detection, frame: int) -> None:
        self.filter.update(_to_xyah(detection.box))
        self.detection = detection
        self.last_frame = frame
        self.confirmed, self.lost = True, False


class ByteTracker:
    def __init__(self, config: TrackerConfig, fps: float) -> None:
        self.config = config
        self.max_lost = round(config.lost_seconds * fps)
        self.tracks: list[Track] = []
        self.frame = 0
        self._next_id = 1

    def update(self, detections: Sequence[Detection]) -> list[Track]:
        """Advance one frame and return the tracks matched in it."""
        self.frame += 1
        cfg = self.config
        high = [d for d in detections if d.score >= cfg.high_score]
        low = [d for d in detections if cfg.low_score < d.score < cfg.high_score]

        for track in self.tracks:
            if track.confirmed:
                track.filter.predict(freeze_height=track.lost)

        confirmed = [t for t in self.tracks if t.confirmed]
        tentative = [t for t in self.tracks if not t.confirmed]

        rest, high = self._associate(confirmed, high, cfg.match_cost, fuse_score=True)
        active = [t for t in rest if not t.lost]
        unmatched, _ = self._associate(active, low, 0.5, fuse_score=False)
        for track in unmatched:
            track.lost = True

        # A track seen only once has to be confirmed on the very next frame.
        dropped, high = self._associate(tentative, high, 0.7, fuse_score=True)
        gone = {id(t) for t in dropped}

        for detection in high:
            if detection.score >= cfg.new_track_score:
                track = Track(detection, self.frame)
                track.id = self._next_id
                self._next_id += 1
                track.confirmed = self.frame == 1
                self.tracks.append(track)

        self.tracks = [
            t
            for t in self.tracks
            if id(t) not in gone and self.frame - t.last_frame <= self.max_lost
        ]
        self._remove_duplicates()
        return [t for t in self.tracks if t.last_frame == self.frame and t.confirmed]

    def _associate(
        self,
        tracks: list[Track],
        detections: list[Detection],
        max_cost: float,
        *,
        fuse_score: bool,
    ) -> tuple[list[Track], list[Detection]]:
        if not tracks or not detections:
            return tracks, detections
        overlap = iou(np.stack([t.box for t in tracks]), np.stack([d.box for d in detections]))
        if fuse_score:
            overlap = overlap * np.array([d.score for d in detections])
        cost = 1 - overlap
        # Leaving a pair unmatched costs `max_cost`, so a bad match never displaces a good one.
        rows, cols = linear_sum_assignment(np.minimum(cost, max_cost))
        used_tracks, used_detections = set(), set()
        for r, c in zip(rows, cols, strict=True):
            if cost[r, c] < max_cost:
                tracks[r].match(detections[c], self.frame)
                used_tracks.add(r)
                used_detections.add(c)
        return (
            [t for i, t in enumerate(tracks) if i not in used_tracks],
            [d for i, d in enumerate(detections) if i not in used_detections],
        )

    def _remove_duplicates(self) -> None:
        """When a lost and a live track sit on the same object, keep the older one."""
        live = [t for t in self.tracks if not t.lost]
        lost = [t for t in self.tracks if t.lost]
        if not live or not lost:
            return
        same = iou(np.stack([t.box for t in live]), np.stack([t.box for t in lost])) > 0.85
        drop = set()
        for i, j in zip(*np.nonzero(same), strict=True):
            a, b = live[i], lost[j]
            older_is_live = a.last_frame - a.start_frame > b.last_frame - b.start_frame
            drop.add(id(b if older_is_live else a))
        self.tracks = [t for t in self.tracks if id(t) not in drop]


def iou(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Pairwise intersection over union of two sets of x1, y1, x2, y2 boxes."""
    top_left = np.maximum(a[:, None, :2], b[None, :, :2])
    bottom_right = np.minimum(a[:, None, 2:], b[None, :, 2:])
    inter = np.prod(np.clip(bottom_right - top_left, 0, None), axis=2)
    area_a = np.prod(a[:, 2:] - a[:, :2], axis=1)
    area_b = np.prod(b[:, 2:] - b[:, :2], axis=1)
    result: np.ndarray = inter / np.maximum(area_a[:, None] + area_b[None] - inter, 1e-9)
    return result


def _to_xyah(box: np.ndarray) -> np.ndarray:
    w, h = box[2] - box[0], max(box[3] - box[1], 1e-3)
    return np.array([(box[0] + box[2]) / 2, (box[1] + box[3]) / 2, w / h, h])
