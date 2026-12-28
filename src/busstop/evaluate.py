"""Compare a run with the hand-made labels."""

from __future__ import annotations

import csv
import tomllib
from dataclasses import asdict, dataclass
from pathlib import Path
from statistics import median
from typing import Any

from .occupancy import Result


@dataclass(frozen=True, slots=True)
class Label:
    t: float
    people: int
    view_blocked: bool


@dataclass(frozen=True, slots=True)
class Scores:
    mae_clear: float
    exact_clear: str
    mae_blocked: float
    bias_blocked: float
    mae_all: float
    exact_all: str
    bus_stops_s: float | None
    bus_departs_s: float | None
    bus_clears_s: float | None
    waiting_before: float
    waiting_after: float
    identities_kept: int
    visits: int

    def as_dict(self) -> dict[str, Any]:
        return {k: round(v, 2) if isinstance(v, float) else v for k, v in asdict(self).items()}


def load_labels(path: Path) -> list[Label]:
    with path.open(newline="") as fh:
        return [
            Label(float(r["t"]), int(r["people"]), r["view_blocked"] == "yes")
            for r in csv.DictReader(fh)
        ]


def load_bus(path: Path) -> dict[str, float]:
    with path.open("rb") as fh:
        return tomllib.load(fh)


def estimates(result: Result, labels: list[Label]) -> list[int]:
    return [result.at(label.t).occupancy for label in labels]


def score(result: Result, labels: list[Label], bus: dict[str, float]) -> Scores:
    errors = [
        (guess - label.people, label.view_blocked)
        for guess, label in zip(estimates(result, labels), labels, strict=True)
    ]
    clear = [e for e, blocked in errors if not blocked]
    hidden = [e for e, blocked in errors if blocked]
    everything = clear + hidden

    call = result.buses[0] if result.buses else None
    # Same windows for every configuration: just before the bus hides anyone, and
    # once the view has been clear for a few seconds.
    before = _window(result, bus["stops"] - 6, bus["stops"] - 4)
    after = _window(result, bus["clears"] + 3, bus["clears"] + 5)
    return Scores(
        mae_clear=_mean(abs(e) for e in clear),
        exact_clear=f"{clear.count(0)}/{len(clear)}",
        mae_blocked=_mean(abs(e) for e in hidden),
        bias_blocked=_mean(hidden),
        mae_all=_mean(abs(e) for e in everything),
        exact_all=f"{everything.count(0)}/{len(everything)}",
        bus_stops_s=call.stops if call else None,
        bus_departs_s=call.departs if call else None,
        bus_clears_s=call.clears if call else None,
        waiting_before=before[0],
        waiting_after=after[0],
        identities_kept=len(before[1] & after[1]),
        visits=len(result.visits),
    )


def _window(result: Result, start: float, end: float) -> tuple[float, set[int]]:
    frames = [f for f in result.frames if start <= f.t <= end]
    ids = {p.id for f in frames for p in f.people if p.counted}
    return float(median(f.occupancy for f in frames)), ids


def _mean(values: Any) -> float:
    items = list(values)
    return sum(items) / len(items) if items else float("nan")
