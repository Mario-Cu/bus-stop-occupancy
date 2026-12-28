"""Command line: detect, count, evaluate, calibrate, anonymize, demo."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

from .config import load_scene
from .detections import PERSON, DetectionCache
from .evaluate import estimates, load_bus, load_labels, score
from .occupancy import run

CACHE = Path("data/detections.json.gz")
SCENE = Path("config/scene.toml")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="busstop", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    def command(name: str, text: str) -> argparse.ArgumentParser:
        p = commands.add_parser(name, help=text, description=text)
        p.add_argument("--cache", type=Path, default=CACHE, help="cached detections")
        p.add_argument("--scene", type=Path, default=SCENE, help="scene configuration")
        return p

    p = command("detect", "Run the network over a video and cache what it finds.")
    p.add_argument("video", type=Path)
    p.add_argument("--model", default="yolo26s-seg.pt")
    p.add_argument("--start", type=float, default=0.0, help="time of the first frame, in seconds")
    p.set_defaults(run=_detect)

    p = command("count", "Count people and buses, and print what happened.")
    p.add_argument("--csv", type=Path, help="write occupancy per frame to this file")
    p.set_defaults(run=_count)

    p = command("evaluate", "Compare one or more scene files with the hand-made labels.")
    p.add_argument("--labels", type=Path, default=Path("data/labels.csv"))
    p.add_argument("--bus", type=Path, default=Path("data/bus.toml"))
    p.add_argument("--against", type=Path, nargs="*", default=[], help="more scenes to compare")
    p.add_argument("--json", type=Path, help="write the scores to this file")
    p.set_defaults(run=_evaluate)

    p = command("calibrate", "Fit how tall a person looks at each row of the image.")
    p.add_argument("--until", type=float, default=29.0, help="use only frames before this time")
    p.set_defaults(run=_calibrate)

    p = command("anonymize", "Make a clip of the video that can be published.")
    p.add_argument("video", type=Path)
    p.add_argument("output", type=Path)
    p.set_defaults(run=_anonymize)

    p = command("demo", "Write the data file the web demo reads.")
    p.add_argument("output", type=Path, nargs="?", default=Path("demo/data.json"))
    p.set_defaults(run=_demo)

    args = parser.parse_args(argv)
    result: int = args.run(args)
    return result


def _detect(args: argparse.Namespace) -> int:
    from .detect import detect_video

    def progress(done: int, total: int, seconds: float) -> None:
        print(f"\r{done}/{total} frames, {done / seconds:.1f} fps", end="", file=sys.stderr)

    cache = detect_video(
        args.video,
        model=args.model,
        close_up=load_scene(args.scene).close_up,
        start_s=args.start,
        progress=progress,
    )
    cache.save(args.cache)
    print(f"\n{len(cache.frames)} frames saved to {args.cache}")
    return 0


def _count(args: argparse.Namespace) -> int:
    result = run(DetectionCache.load(args.cache), load_scene(args.scene))
    for bus in result.buses:
        times = [("arrives", bus.arrives), ("stops", bus.stops), ("departs", bus.departs)]
        times.append(("clears the stop", bus.clears))
        print("Bus: " + ", ".join(f"{k} at {v:.1f} s" for k, v in times if v is not None))
    print(f"\n{'person':>6}  {'from':>6}  {'to':>6}  {'stayed':>7}")
    for v in result.visits:
        note = "  (lost sight, recognised later)" if v.resumed else ""
        print(f"{v.person:>6}  {v.entered:>6.1f}  {v.left:>6.1f}  {v.seconds:>6.1f}s{note}")
    if args.csv:
        with args.csv.open("w", newline="") as fh:
            writer = csv.writer(fh)
            writer.writerow(["t", "occupancy", "bay_cover", "bus_at_stop", "bus_standing"])
            for f in result.frames:
                row = [f"{f.t:.3f}", f.occupancy, f"{f.bay_cover:.3f}"]
                writer.writerow([*row, int(f.bus_at_stop), int(f.bus_standing)])
    return 0


def _evaluate(args: argparse.Namespace) -> int:
    cache = DetectionCache.load(args.cache)
    labels, bus = load_labels(args.labels), load_bus(args.bus)
    names, tables, guesses = [], [], []
    for path in [args.scene, *args.against]:
        result = run(cache, load_scene(path))
        names.append(path.stem)
        tables.append(score(result, labels, bus).as_dict())
        guesses.append(estimates(result, labels))

    truth = {
        "bus_stops_s": bus["stops"],
        "bus_departs_s": bus["departs"],
        "bus_clears_s": bus["clears"],
        "waiting_before": bus["waiting_before"],
        "waiting_after": bus["waiting_after"],
        "identities_kept": bus["waiting_after"],
    }
    print(f"{'':<18}{'labels':>10}" + "".join(f"{n:>14}" for n in names))
    for key in tables[0]:
        cells = "".join(f"{table[key]!s:>14}" for table in tables)
        print(f"{key:<18}{truth.get(key, '')!s:>10}{cells}")
    print(f"\n{'t':>4}  {'view':<8}{'labels':>6}" + "".join(f"{n:>12}" for n in names))
    for i, label in enumerate(labels):
        view = "blocked" if label.view_blocked else "clear"
        cells = "".join(f"{g[i]:>12}" for g in guesses)
        print(f"{label.t:>4.0f}  {view:<8}{label.people:>6}{cells}")
    if args.json:
        payload = dict(zip(names, tables, strict=True))
        args.json.write_text(json.dumps(payload, indent=2) + "\n")
    return 0


def _calibrate(args: argparse.Namespace) -> int:
    cache = DetectionCache.load(args.cache)
    rows = [
        (d.box[1], d.height)
        for i, frame in enumerate(cache.frames)
        if cache.time_of(i) < args.until
        for d in frame
        if d.cls == PERSON and d.score > 0.6 and min(d.box[0], d.box[1]) > 5
        and d.box[2] < cache.width - 5 and d.box[3] < cache.height - 5
    ]  # fmt: skip
    top, height = np.array(rows).T
    slope, base = np.polyfit(top, height, 1)
    error = np.median(np.abs(slope * top + base - height))
    print(f"height_slope = {slope:.4f}\nheight_base = {base:.1f}")
    print(f"# {len(rows)} detections, median error {error:.1f} px")
    return 0


def _anonymize(args: argparse.Namespace) -> int:
    from .anonymize import anonymize, load_privacy

    cache = DetectionCache.load(args.cache)
    anonymize(args.video, args.output, cache, load_scene(args.scene), load_privacy(args.scene))
    print(f"{args.output}: {args.output.stat().st_size / 1e6:.1f} MB. Watch it before publishing.")
    return 0


def _demo(args: argparse.Namespace) -> int:
    from .anonymize import load_privacy
    from .demo import export

    cache = DetectionCache.load(args.cache)
    size = export(run(cache, load_scene(args.scene)), cache, load_privacy(args.scene), args.output)
    print(f"{args.output}: {size / 1e6:.2f} MB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
