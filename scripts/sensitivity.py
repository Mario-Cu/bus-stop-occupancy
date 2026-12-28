"""Move one threshold at a time and see how much the answers depend on it.

The rules were written while looking at this recording, so a good score alone proves
little. If a small nudge broke it, the thresholds would be fitted to the labels.
    python scripts/sensitivity.py
"""

from pathlib import Path

from busstop.config import load_scene
from busstop.detections import DetectionCache
from busstop.evaluate import load_bus, load_labels, score
from busstop.occupancy import run

FACTORS = (0.75, 1.25)
NAMES = [
    "enter_s", "leave_outside_s", "leave_unseen_s", "duplicate_overlap", "duplicate_max_score",
    "passenger_overlap", "fragment_min_score", "reid_distance", "reid_distance_long",
    "reid_speed_px_s",
]  # fmt: skip


def main() -> None:
    cache = DetectionCache.load(Path("data/detections.json.gz"))
    scene = load_scene(Path("config/scene.toml"))
    labels, bus = load_labels(Path("data/labels.csv")), load_bus(Path("data/bus.toml"))

    def row(name: str, **changes: float) -> None:
        s = score(run(cache, scene.with_rules(**changes)), labels, bus)
        print(
            f"{name:<30}{s.mae_clear:>8.2f}{s.mae_blocked:>9.2f}{s.identities_kept:>7}", flush=True
        )

    print(f"{'':<30}{'clear':>8}{'blocked':>9}{'kept':>7}")
    row("as configured")
    for name in NAMES:
        value = getattr(scene.rules, name)
        for factor in FACTORS:
            new = min(value * factor, 0.99) if name.endswith("overlap") else value * factor
            row(f"{name} = {new:.2f}", **{name: new})


if __name__ == "__main__":
    main()
