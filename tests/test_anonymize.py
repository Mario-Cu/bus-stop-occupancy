from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from helpers import SIZE, corners, person, scene, video

from busstop.anonymize import Privacy, frame_for_release, head_boxes, nearby
from busstop.demo import export
from busstop.detections import CAR, Detection
from busstop.occupancy import run

PRIVACY = Privacy(
    crop=(0, 0, *SIZE),
    output=SIZE,
    facade=np.array([[0, 0], [800, 0], [800, 100], [0, 100]]),
    signs=[np.array([700, 520, 760, 560])],
    bus_front=0.3,
    bus_length=560,
    bus_slope=0.45,
)


def noise() -> np.ndarray:
    """Fine detail everywhere, so anything left unblurred stands out."""
    rng = np.random.default_rng(0)
    return rng.integers(0, 256, (SIZE[1], SIZE[0], 3), dtype=np.uint8)


def detail(image: np.ndarray, box: tuple[int, int, int, int]) -> float:
    x1, y1, x2, y2 = box
    return float(image[y1:y2, x1:x2].std())


def car(x1: float, x2: float, outline_to: float | None = None) -> Detection:
    box = np.array([x1, 400, x2, 480], float)
    shape = box.copy()
    shape[2] = outline_to or x2
    return Detection(CAR, 0.8, box, corners(shape))


def test_heads_signs_and_shop_fronts_lose_their_detail() -> None:
    cache = video([[person(300, 300, score=0.11)]])
    out = frame_for_release(noise(), cache.frames[0], head_boxes(cache)[0], scene(), PRIVACY)
    assert detail(out, (290, 212, 310, 232)) < 25  # head
    assert detail(out, (705, 525, 755, 555)) < 25  # sign
    assert detail(out, (0, 0, 800, 90)) < 25  # shops
    assert detail(out, (500, 250, 600, 350)) > 60  # the rest is untouched


def test_a_car_split_by_a_lamp_post_is_hidden_whole() -> None:
    out = frame_for_release(noise(), [car(200, 400, outline_to=320)], [], scene(), PRIVACY)
    assert detail(out, (330, 410, 395, 470)) < 25


def test_people_and_cars_stay_hidden_when_a_detection_is_missed() -> None:
    cache = video([[person(300, 300), car(500, 600)], [], [person(304, 300), car(500, 600)]])
    assert head_boxes(cache)[1]
    assert any(d.cls == CAR for d in nearby(cache, 1))


def test_the_demo_file_has_what_the_page_reads(tmp_path: Path) -> None:
    labels = tmp_path / "labels.csv"
    labels.write_text("t,people,view_blocked,note\n1,1,no,\n")
    cache = video([[person(300, 300)] for _ in range(20)])
    export(run(cache, scene()), cache, PRIVACY, tmp_path / "data.json", labels=labels)
    data = json.loads((tmp_path / "data.json").read_text())
    assert data["fps"] == pytest.approx(5)
    assert len(data["frames"]) == 10
    assert data["frames"][-1]["n"] == 1
    number, _, counted, *_ = data["frames"][-1]["p"][0]
    assert (number, counted) == (1, 1)
