"""From detections to answers: who is waiting, and is there a bus at the stop?"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import NamedTuple

import cv2
import numpy as np

from . import appearance
from .config import Scene
from .detections import LARGE_VEHICLES, PERSON, Detection, DetectionCache, share_inside
from .tracking import ByteTracker, Track, iou

#: Colour samples averaged before a person can be recognised, and at most.
MIN_SAMPLES, MAX_SAMPLES = 5, 30


@dataclass(slots=True)
class Person:
    id: int
    first_seen: float
    first_foot: tuple[float, float]
    last_seen: float
    last_foot: tuple[float, float]
    box: np.ndarray | None = None
    inside: bool = False
    waited: bool = False  # has counted at some point
    entered: float | None = None
    frames_in: int = 0
    frames_outside: int = 0
    frames_unseen: int = 0
    colour: np.ndarray | None = None
    samples: int = 0
    known: bool = False  # already matched, or old enough that it never will be

    @property
    def recognisable(self) -> bool:
        return self.colour is not None and self.samples >= MIN_SAMPLES


@dataclass(slots=True)
class Visit:
    person: int
    entered: float
    left: float
    lost_sight: bool = False  # ended because we stopped seeing them, not because they walked out
    resumed: bool = False  # sight of them was lost at some point and recovered

    @property
    def seconds(self) -> float:
        return self.left - self.entered


@dataclass(slots=True)
class SeenPerson:
    id: int
    box: np.ndarray
    polygon: np.ndarray
    foot: tuple[float, float]
    in_zone: bool
    counted: bool
    can_start: bool  # clear enough to begin a wait, not just continue one


class Sighting(NamedTuple):
    track: Track
    foot: tuple[float, float]
    whole: bool  # head to feet
    cut_by_bus: bool  # the bus hides their legs


@dataclass(slots=True)
class FrameState:
    t: float
    people: list[SeenPerson]
    bus: Detection | None  # the large vehicle over the bay, if any
    occupancy: int
    bay_cover: float
    bus_at_stop: bool
    bus_standing: bool


@dataclass(slots=True)
class BusCall:
    arrives: float  # starts covering the bay
    stops: float | None = None  # first stands still
    departs: float | None = None  # moves off
    clears: float | None = None  # bay free again


@dataclass(slots=True)
class Result:
    scene: Scene
    frames: list[FrameState]
    visits: list[Visit]
    buses: list[BusCall]
    recognised: list[tuple[float, int, float]] = field(default_factory=list)
    aliases: dict[int, int] = field(
        default_factory=dict
    )  # provisional id -> who it turned out to be

    def identity(self, person: int) -> int:
        while person in self.aliases:
            person = self.aliases[person]
        return person

    def at(self, t: float) -> FrameState:
        return min(self.frames, key=lambda f: abs(f.t - t))


class OccupancyCounter:
    """State machine fed one frame at a time, so it would work on a live camera."""

    def __init__(self, scene: Scene, fps: float, size: tuple[int, int]) -> None:
        self.scene, self.fps = scene, fps
        r = scene.rules
        self._enter = max(1, round(r.enter_s * fps))
        self._leave_outside = max(1, round(r.leave_outside_s * fps))
        self._leave_unseen = max(1, round(r.leave_unseen_s * fps))
        self._hold = max(1, round(r.bay_hold_s * fps))
        width, height = size
        self._bay = np.zeros((height, width), np.uint8)
        cv2.fillPoly(self._bay, [scene.bay], 1)
        self._bay_area = int(self._bay.sum())

        self.tracker = ByteTracker(scene.tracker, fps)
        self._person_of: dict[int, int] = {}  # track id -> person id
        self._people: dict[int, Person] = {}
        self._visits: list[Visit] = []
        self._buses: list[BusCall] = []
        self._recognised: list[tuple[float, int, float]] = []
        self._aliases: dict[int, int] = {}
        self._bus_edge: list[tuple[float, float]] = []
        self._covered = self._clear = 0
        self._at_stop = False
        self._still = self._moving = 0

    # ------------------------------------------------------------------ frame

    def update(self, t: float, detections: Sequence[Detection]) -> FrameState:
        large = [d for d in detections if d.cls in LARGE_VEHICLES]
        bus_mask, bus = self._bus_mask(large)
        kept = self._drop_false_people(detections, bus_mask)
        tracks = self.tracker.update(kept)

        cover = 0.0
        if bus is not None:
            cover = float((bus_mask & self._bay).sum()) / self._bay_area
        standing = self._follow_bus(t, cover, bus)

        seen: dict[int, Sighting] = {}
        for track in tracks:
            if track.detection.cls != PERSON:
                continue
            if track.id not in self._person_of:
                self._person_of[track.id] = self._handover(track, tracks) or track.id
            pid = self._person_of[track.id]
            seen[pid] = self._sight(track, bus_mask)
        self._follow_people(t, seen, clean_view=cover < 0.05)
        if self.scene.rules.reid:
            seen = self._recognise(t, seen)

        people = [
            SeenPerson(
                id=pid,
                box=s.track.detection.box,
                polygon=s.track.detection.polygon,
                foot=s.foot,
                in_zone=self._in_zone(s.foot),
                counted=self._people[pid].inside,
                can_start=self._can_start(s),
            )
            for pid, s in seen.items()
        ]
        return FrameState(
            t=t,
            people=people,
            bus=bus,
            occupancy=sum(p.inside for p in self._people.values()),
            bay_cover=cover,
            bus_at_stop=self._at_stop,
            bus_standing=standing,
        )

    def finish(self, frames: list[FrameState]) -> Result:
        for p in self._people.values():
            if p.inside and p.entered is not None:
                self._visits.append(Visit(p.id, p.entered, p.last_seen))
        visits = _merge_visits(self._visits)
        return Result(self.scene, frames, visits, self._buses, self._recognised, self._aliases)

    # -------------------------------------------------------------- detections

    def _bus_mask(self, large: list[Detection]) -> tuple[np.ndarray, Detection | None]:
        """Mask of the vehicle big enough to be a bus that covers most of the bay."""
        best, best_mask, best_cover = None, np.zeros_like(self._bay), -1
        for d in large:
            if len(d.polygon) < 3:
                continue
            canvas = np.zeros_like(self._bay)
            cv2.fillPoly(canvas, [d.polygon], 1)
            if int(canvas.sum()) < self.scene.rules.bus_min_area:
                continue
            cover = int((canvas & self._bay).sum())
            if cover > best_cover:
                best, best_mask, best_cover = d, canvas, cover
        return best_mask, best

    def _drop_false_people(
        self, detections: Sequence[Detection], bus_mask: np.ndarray
    ) -> list[Detection]:
        r = self.scene.rules
        people = [d for d in detections if d.cls == PERSON]
        others = [d for d in detections if d.cls != PERSON]
        kept: list[Detection] = []
        for d in sorted(people, key=lambda d: -d.score):
            if d.score < r.duplicate_max_score and any(
                _same_body(d.box, k.box, r.duplicate_overlap) for k in kept
            ):
                continue
            if _share_of_mask(d.box, bus_mask) > r.passenger_overlap:
                continue
            kept.append(d)
        return kept + others

    def _can_start(self, s: Sighting) -> bool:
        clear = s.track.detection.score >= self.scene.rules.fragment_min_score
        return s.whole or s.cut_by_bus or clear

    def _sight(self, track: Track, bus_mask: np.ndarray) -> Sighting:
        """Where the person stands, and how much of them we see."""
        d = track.detection
        x = float(d.box[0] + d.box[2]) / 2
        top, bottom = float(d.box[1]), float(d.box[3])
        expected = self.scene.expected_height(top)
        whole = d.height >= 0.8 * expected
        row = min(int(bottom) + 8, bus_mask.shape[0] - 1)
        col = min(max(int(x), 0), bus_mask.shape[1] - 1)
        cut = not whole and bool(bus_mask[row, col])
        if cut and self.scene.rules.complete_legs:
            bottom = top + expected
        return Sighting(track, (x, bottom), whole, cut)

    def _handover(self, new: Track, tracks: list[Track]) -> int | None:
        """The tracker sometimes drops someone and starts again a moment later on the spot.

        Without this the person counts twice while the old track runs out.
        """
        if not self.scene.rules.reid:
            return None
        busy = {self._person_of[k.id] for k in tracks if k.id in self._person_of}
        near = [
            (float(iou(new.detection.box[None], p.box[None])[0, 0]), pid)
            for pid, p in self._people.items()
            if pid not in busy and p.frames_unseen <= self._leave_unseen and p.box is not None
        ]
        overlap, pid = max(near, default=(0.0, 0))
        return pid if overlap > 0.3 else None

    def _in_zone(self, foot: tuple[float, float]) -> bool:
        return cv2.pointPolygonTest(self.scene.waiting, foot, False) >= 0

    # ------------------------------------------------------------------ people

    def _follow_people(
        self,
        t: float,
        seen: dict[int, Sighting],
        *,
        clean_view: bool,
    ) -> None:
        for pid, sighting in seen.items():
            track, foot, whole, _ = sighting
            p = self._people.get(pid)
            if p is None:
                p = self._people[pid] = Person(pid, t, foot, t, foot)
            p.last_seen, p.last_foot, p.frames_unseen = t, foot, 0
            p.box = track.detection.box
            if self._in_zone(foot):
                # A faint fragment that nothing explains (a bag, a pushchair) cannot start a wait.
                if p.inside or self._can_start(sighting):
                    p.frames_in += 1
                p.frames_outside = 0
                if not p.inside and p.frames_in >= self._enter:
                    p.inside, p.waited, p.entered = True, True, t
            else:
                p.frames_outside += 1
                if p.frames_outside >= self._leave_outside:
                    self._leave(p)
            colour = track.detection.colour
            if clean_view and whole and colour is not None:
                p.samples = min(p.samples + 1, MAX_SAMPLES)
                p.colour = (
                    colour.copy()
                    if p.colour is None
                    else p.colour + (colour - p.colour) / p.samples
                )
        for pid, p in self._people.items():
            if pid not in seen:
                p.frames_unseen += 1
                if p.frames_unseen + p.frames_outside >= self._leave_unseen:
                    self._leave(p)
        memory = self.scene.rules.reid_memory_s if self.scene.rules.reid else 0
        self._people = {
            k: p
            for k, p in self._people.items()
            if p.inside or p.frames_unseen <= self._leave_unseen or t - p.last_seen < memory
        }

    def _leave(self, p: Person) -> None:
        if p.inside and p.entered is not None:
            self._visits.append(Visit(p.id, p.entered, p.last_seen, p.frames_unseen > 0))
        p.inside, p.entered, p.frames_in = False, None, 0

    def _recognise(self, t: float, seen: dict[int, Sighting]) -> dict[int, Sighting]:
        """Match newcomers with people we lost sight of, by clothes and plausible distance."""
        r = self.scene.rules
        newcomers = [
            self._people[pid]
            for pid in seen
            if self._people[pid].inside
            and not self._people[pid].known
            and self._people[pid].recognisable
        ]
        if not newcomers:
            return seen
        lost = [
            p for pid, p in self._people.items() if pid not in seen and p.waited and p.recognisable
        ]
        pairs = []
        for new in newcomers:
            for old in lost:
                gap = new.first_seen - old.last_seen
                if gap <= 0:
                    continue
                walked = float(np.hypot(*np.subtract(new.first_foot, old.last_foot)))
                if walked > 40 + r.reid_speed_px_s * gap:
                    continue
                assert new.colour is not None and old.colour is not None
                d = appearance.distance(new.colour, old.colour)
                if d < (r.reid_distance if gap <= r.reid_short_s else r.reid_distance_long):
                    pairs.append((d, new.id, old.id))
        renamed: dict[int, int] = {}
        for d, new_id, old_id in sorted(pairs):
            if new_id in renamed or old_id in renamed.values():
                continue
            renamed[new_id] = old_id
            self._merge(new_id, old_id)
            self._recognised.append((t, old_id, d))
        for p in newcomers:
            p.known = True
        return {renamed.get(pid, pid): value for pid, value in seen.items()}

    def _merge(self, new_id: int, old_id: int) -> None:
        new, old = self._people.pop(new_id), self._people.pop(old_id)
        new.id, new.known = old_id, True
        self._aliases[new_id] = old_id
        new.waited = True
        new.first_seen, new.first_foot = old.first_seen, old.first_foot
        self._people[old_id] = new
        self._person_of = {k: old_id if v == new_id else v for k, v in self._person_of.items()}
        for visit in self._visits:
            if visit.person == new_id:
                visit.person = old_id

    # --------------------------------------------------------------------- bus

    def _follow_bus(self, t: float, cover: float, bus: Detection | None) -> bool:
        r = self.scene.rules
        if cover >= r.bay_covered:
            self._covered, self._clear = self._covered + 1, 0
        elif cover < r.bay_clear:
            self._covered, self._clear = 0, self._clear + 1
        since = t - (self._hold - 1) / self.fps
        if not self._at_stop and self._covered >= self._hold:
            self._at_stop = True
            self._buses.append(BusCall(arrives=since))
        elif self._at_stop and self._clear >= self._hold:
            self._at_stop = False
            self._buses[-1].clears = since
            if self._buses[-1].departs is None and self._buses[-1].stops is not None:
                self._buses[-1].departs = since

        standing = self._is_still(t, bus) and self._at_stop
        self._still = self._still + 1 if standing else 0
        if self._at_stop:
            call = self._buses[-1]
            if standing and call.stops is None and self._still >= self._hold // 2:
                # Speed is measured over a window, and the whole window is already still.
                call.stops = max(call.arrives, self._bus_edge[0][0] - self._still / self.fps)
            elif call.stops is not None and call.departs is None and not standing:
                self._moving += 1
                if self._moving >= self._hold // 2:
                    call.departs = t - self._moving / self.fps
            else:
                self._moving = 0
        return standing

    def _is_still(self, t: float, bus: Detection | None) -> bool:
        """The rear end of the bus is never hidden by the shelter, so follow that corner."""
        if bus is None:
            self._bus_edge.clear()
            return False
        self._bus_edge.append((t, float(bus.box[2])))
        while t - self._bus_edge[0][0] > 1.0:
            self._bus_edge.pop(0)
        if len(self._bus_edge) < self.fps / 2:
            return False
        times, edges = np.array(self._bus_edge).T
        speed = np.polyfit(times - times[0], edges, 1)[0]
        return bool(abs(speed) < self.scene.rules.bus_still_px_s)


def run(cache: DetectionCache, scene: Scene) -> Result:
    counter = OccupancyCounter(scene, cache.fps, (cache.width, cache.height))
    detections = cache.seen(close_up=scene.close_up is not None)
    frames = [counter.update(cache.time_of(i), seen) for i, seen in enumerate(detections)]
    return counter.finish(frames)


def _merge_visits(visits: list[Visit]) -> list[Visit]:
    """Join two visits when all that separates them is time out of sight.

    Someone who walks out and comes back made two visits. Someone who was hidden
    and then recognised never stopped waiting.
    """
    merged: list[Visit] = []
    latest: dict[int, Visit] = {}
    for v in sorted(visits, key=lambda v: v.entered):
        previous = latest.get(v.person)
        if previous is not None and previous.lost_sight:
            previous.left, previous.lost_sight, previous.resumed = v.left, v.lost_sight, True
        else:
            merged.append(v)
            latest[v.person] = v
    return merged


def _same_body(a: np.ndarray, b: np.ndarray, overlap: float) -> bool:
    """Two boxes on one person share head and feet. Someone standing behind does not."""
    height = max(a[3] - a[1], b[3] - b[1])
    level = max(abs(a[1] - b[1]), abs(a[3] - b[3])) < 0.12 * height
    return bool(level) and share_inside(a, b) > overlap


def _share_of_mask(box: np.ndarray, mask: np.ndarray) -> float:
    x1, y1, x2, y2 = (max(int(v), 0) for v in box)
    patch = mask[y1:y2, x1:x2]
    return float(patch.mean()) if patch.size else 0.0
