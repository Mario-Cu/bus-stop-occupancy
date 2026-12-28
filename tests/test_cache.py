from __future__ import annotations

from pathlib import Path

import numpy as np
from helpers import RED, bus, person, video

from busstop.appearance import describe, distance
from busstop.detect import main_outline
from busstop.detections import DetectionCache, merge


def test_the_cache_survives_a_round_trip(tmp_path: Path) -> None:
    path = tmp_path / "cache.json.gz"
    video([[person(300, 300, colour=RED), bus(0, 400)], []]).save(path)
    loaded = DetectionCache.load(path)
    assert [len(f) for f in loaded.frames] == [2, 0]
    first = loaded.frames[0][0]
    np.testing.assert_allclose(first.box, [280, 210, 320, 300])
    assert first.colour is not None and distance(first.colour, RED) < 1e-3
    again = tmp_path / "again.json.gz"
    loaded.save(again)
    assert again.read_bytes() == path.read_bytes()


def test_colour_ignores_the_background() -> None:
    box = np.array([10, 10, 50, 90], float)
    outline = np.array([[20, 10], [40, 10], [40, 90], [20, 90]])
    grey, green = np.full((100, 60, 3), 120, np.uint8), np.zeros((100, 60, 3), np.uint8)
    green[..., 1] = 200
    for street in (grey, green):
        street[10:91, 20:41] = (40, 40, 200)
    a, b = describe(grey, outline, box), describe(green, outline, box)
    assert a is not None and b is not None and distance(a, b) < 0.01


def test_too_small_to_describe() -> None:
    box = np.array([0, 0, 8, 8], float)
    assert describe(np.zeros((20, 20, 3), np.uint8), box.reshape(2, 2), box) is None


def test_the_second_look_adds_people_and_does_not_double_them() -> None:
    wide = [person(300, 300, score=0.7)]
    same, head = person(304, 300, score=0.6), person(500, 230, height=25, score=0.4)
    cache = video([wide])
    cache.close_frames = [[same, head]]
    assert len(cache.seen(close_up=False)[0]) == 1
    [merged] = cache.seen(close_up=True)
    assert [d.score for d in merged] == [0.7, 0.4]


def test_a_person_cut_by_the_edge_of_the_close_up_does_not_replace_the_whole() -> None:
    whole, half = person(300, 300, score=0.6), person(300, 300, height=45, score=0.9)
    assert merge([whole], [half]) == [whole]


def test_only_the_main_piece_of_a_mask_is_kept() -> None:
    # A bus and a far-away blob joined by a line of zero width, as YOLO returns them.
    joined = np.array([[0, 0], [400, 0], [400, 200], [800, 200], [840, 200], [840, 240],
                       [800, 240], [800, 200], [400, 200], [0, 200]])  # fmt: skip
    assert main_outline(joined).max(axis=0)[0] <= 401
