from __future__ import annotations

import numpy as np
from helpers import person

from busstop.tracking import ByteTracker, TrackerConfig, iou


def test_iou() -> None:
    a = np.array([[0, 0, 10, 10]], float)
    b = np.array([[0, 0, 10, 10], [5, 0, 15, 10], [20, 20, 30, 30]], float)
    np.testing.assert_allclose(iou(a, b), [[1, 1 / 3, 0]])


def test_ids_survive_people_passing_each_other() -> None:
    tracker = ByteTracker(TrackerConfig(), fps=30)
    ids = []
    for i in range(60):
        tracks = tracker.update([person(100 + 4 * i, 300), person(340 - 4 * i, 330)])
        ids.append({t.id for t in tracks})
    assert ids[0] == ids[-1] and len(ids[-1]) == 2


def test_a_weak_detection_keeps_a_track_but_cannot_start_one() -> None:
    tracker = ByteTracker(TrackerConfig(), fps=30)
    assert [tracker.update([person(100, 300, score=0.15)]) for _ in range(5)] == [[]] * 5
    for _ in range(5):
        first = tracker.update([person(100, 300)])
    for _ in range(20):
        weak = tracker.update([person(100, 300, score=0.15)])
    assert weak[0].id == first[0].id


def test_a_track_is_forgotten_after_the_configured_time() -> None:
    for gap, same in ((25, True), (35, False)):
        tracker = ByteTracker(TrackerConfig(lost_seconds=1.0), fps=30)
        for _ in range(5):
            before = tracker.update([person(100, 300)])
        for _ in range(gap):
            tracker.update([])
        for _ in range(3):
            after = tracker.update([person(100, 300)])
        assert (after[0].id == before[0].id) is same


def test_one_frame_wonders_are_ignored() -> None:
    tracker = ByteTracker(TrackerConfig(), fps=30)
    tracker.update([])
    assert tracker.update([person(100, 300)]) == []
    assert tracker.update([]) == []
