from __future__ import annotations

import numpy as np
import pytest
from helpers import BLUE, FPS, RED, bus, person, scene, video

from busstop.occupancy import run


def counts(frames, **rules):  # type: ignore[no-untyped-def]
    return [f.occupancy for f in run(video(frames), scene(**rules)).frames]


def test_a_person_counts_after_half_a_second_in_the_zone() -> None:
    n = counts([[person(300, 300)] for _ in range(10)])
    assert n[:4] == [0, 0, 0, 0]
    assert n[4:] == [1] * 6


def test_what_matters_is_the_feet_not_the_body() -> None:
    # Head and torso overlap the zone, but the feet are on the road.
    assert counts([[person(300, 380)] for _ in range(20)])[-1] == 0


def test_crossing_the_edge_briefly_does_not_count() -> None:
    frames = [[person(300, 340)] for _ in range(3)] + [[person(300, 356)] for _ in range(20)]
    assert max(counts(frames)) == 0


def test_leaving_on_foot_is_faster_than_flickering_out() -> None:
    inside = [[person(300, 345)] for _ in range(10)]
    walked_out = counts(inside + [[person(300, 352)] for _ in range(12)])
    vanished = counts([*inside, *([[]] * 12)])
    assert walked_out[10:].index(0) == 2  # 0.3 s
    assert vanished[10:].index(0) == 9  # 1.0 s


def test_a_missed_detection_changes_nothing() -> None:
    frames = [[person(300, 300)] for _ in range(30)]
    frames[15] = []
    frames[16] = []
    assert set(counts(frames)[5:]) == {1}


def test_a_weak_second_box_on_the_same_person_is_dropped() -> None:
    pair = [person(300, 300), person(310, 300, score=0.35)]
    frames = [list(pair) for _ in range(20)]
    assert counts(frames)[-1] == 1
    assert counts(frames, duplicate_overlap=1.01)[-1] == 2


def test_two_people_side_by_side_are_both_counted() -> None:
    frames = [[person(300, 300), person(335, 300, score=0.45)] for _ in range(20)]
    assert counts(frames)[-1] == 2


def test_the_driver_is_not_waiting() -> None:
    # Low in the image the driver's box still ends inside the zone, but it is in the bus.
    frames = [[bus(120, 680, top=200), person(300, 345)] for _ in range(20)]
    assert counts(frames)[-1] == 0
    assert counts(frames, passenger_overlap=1.01, complete_legs=False)[-1] == 1


def test_legs_hidden_by_the_bus_are_completed() -> None:
    # Only head and shoulders show above the roof; the visible part ends outside the zone.
    head = person(300, 195, height=30)
    frames = [[bus(120, 680, top=196), head] for _ in range(20)]
    assert counts(frames)[-1] == 1
    assert counts(frames, complete_legs=False)[-1] == 0


def test_someone_cut_off_by_the_image_edge_is_left_alone() -> None:
    frames = [[person(300, 195, height=30)] for _ in range(20)]
    assert counts(frames)[-1] == 0


def hidden_for(seconds: float, before: np.ndarray, after: np.ndarray, x_after: float = 300):  # type: ignore[no-untyped-def]
    gap = round(seconds * FPS)
    return (
        [[person(300, 300, colour=before)] for _ in range(20)]
        + [[bus(120, 680, top=190)] for _ in range(gap)]
        + [[person(x_after, 300, colour=after)] for _ in range(20)]
    )


def test_a_person_hidden_by_the_bus_keeps_their_identity_and_their_wait() -> None:
    result = run(video(hidden_for(20, RED, RED)), scene())
    assert len(result.recognised) == 1
    [visit] = result.visits
    assert visit.resumed
    assert visit.seconds == pytest.approx(23.5, abs=0.2)


def test_someone_in_other_clothes_is_someone_else() -> None:
    result = run(video(hidden_for(20, RED, BLUE)), scene())
    assert result.recognised == []
    assert len(result.visits) == 2


def test_nobody_teleports() -> None:
    result = run(video(hidden_for(1.5, RED, RED, x_after=680)), scene())
    assert result.recognised == []


def test_walking_out_and_back_in_makes_two_visits() -> None:
    def at(foot: float, n: int):  # type: ignore[no-untyped-def]
        return [[person(300, foot, colour=RED)] for _ in range(n)]

    result = run(video(at(345, 20) + at(352, 20) + at(345, 20)), scene())
    assert len(result.visits) == 2
    assert len({v.person for v in result.visits}) == 1


def test_bus_call_is_split_into_arriving_standing_and_leaving() -> None:
    frames = [[]] * 5
    frames += [[bus(700 - 30 * i, 1260 - 30 * i)] for i in range(20)]  # rolls in
    frames += [[bus(100, 660)] for _ in range(40)]  # stands
    frames += [[bus(100 - 30 * i, 660 - 30 * i)] for i in range(30)]  # rolls out
    frames += [[]] * 20
    [call] = run(video(frames), scene()).buses
    assert call.stops is not None and call.departs is not None and call.clears is not None
    assert call.arrives < call.stops < call.departs < call.clears
    assert call.stops == pytest.approx(2.5, abs=0.8)
    assert call.departs == pytest.approx(6.5, abs=0.8)


def test_a_van_in_the_bay_is_not_a_bus() -> None:
    frames = [[bus(300, 400, top=360, bottom=480)] for _ in range(40)]
    assert run(video(frames), scene()).buses == []


def test_a_tracker_that_starts_again_does_not_count_twice() -> None:
    # The box jumps too far for the tracker, but it is plainly the same person.
    frames = [[person(300, 300)] for _ in range(20)] + [[person(318, 312)] for _ in range(20)]
    result = run(video(frames), scene())
    assert max(f.occupancy for f in result.frames) == 1


def test_a_faint_fragment_is_not_a_person() -> None:
    def bag(score: float):  # type: ignore[no-untyped-def]
        return [[person(300, 300, height=50, score=score)] for _ in range(20)]

    assert counts(bag(0.3))[-1] == 0
    assert counts(bag(0.6))[-1] == 1  # clearly seen: someone sitting down
