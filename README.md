# Who is waiting for the bus?

Counts the people waiting at a bus stop from a fixed camera, and recognises them again after a bus has hidden them for almost a minute.

[![The demo: a bus hides the stop, the three people still waiting keep their numbers, and the count changes when the zone is edited](demo/demo.gif)](https://mario-cu.github.io/bus-stop-occupancy/)

**[Open the demo](https://mario-cu.github.io/bus-stop-occupancy/)**: drag the corners of the zone and it counts again in your browser.

## Try it

No GPU, no PyTorch and no video needed: the network's output is in the repository.

```bash
git clone https://github.com/Mario-Cu/bus-stop-occupancy
cd bus-stop-occupancy
make evaluate   # the table below, in under a minute
make count      # every person and every bus, with times
make serve      # the demo, at http://localhost:8000
```

With Docker: `docker build -t busstop . && docker run --rm busstop`.

## How it works

```mermaid
flowchart LR
    V[Video] --> D["YOLO26s-seg<br>whole picture + close-up"]
    D --> C[(Cached<br>detections)]
    C --> T["ByteTrack<br>in NumPy"]
    T --> F["Where are<br>their feet?"]
    F --> O["Count with<br>hysteresis"]
    O --> R["Recognise people<br>who were hidden"]
    C --> B["Is a bus standing<br>at the stop?"]
    B --> F
    B --> O
```

The network is off the shelf. The work is in what happens around it:

- **Feet, not boxes.** A person is waiting if their feet are inside the zone. When the bus hides their legs, the feet are placed using how tall a person looks at that spot.
- **A second, closer look.** Behind the bus only heads are visible, about 25 pixels wide. A second pass over an enlarged crop of the pavement finds heads that the first one misses.
- **Who is not waiting.** The driver, a second box on the same person, and faint fragments such as a bag are left out.
- **Leaving is not the same as disappearing.** Someone seen walking out stops counting after 0.3 s. Someone who is just not detected gets a full second.
- **Recognition.** ByteTrack matches people by position, which is useless after 50 seconds out of sight. People who reappear are compared by the colours they wear and by how far they could have walked.

## Results

The labels are 17 hand counts, one every five seconds, made while watching the video. "Submitted" is where this project started: my coursework for a master's in computer engineering, whose rules are kept in [`config/coursework.toml`](config/coursework.toml).

| | Submitted | Now |
|---|---:|---:|
| Mean error, clear view (7 counts) | 0.57 people | **0.00** |
| Mean error, bus in the way (10 counts) | 1.60 people | **1.30** |
| Exact counts, out of 17 | 5 | **10** |
| People who keep their identity after the bus, out of 3 | 0 | **3** |
| Bus stops / leaves the bay (labels: 34 s / 84 s) | | 33.9 s / 83.6 s |

`make evaluate` prints both columns, and CI fails if they change. The "Submitted" column is recomputed with this code; its count matches the original notebook in 99.2 % of frames and never differs by more than one person. The coursework also had a variant that recognised the three people, but only at the moment a bus left.

### What these numbers do not prove

- **It is one scene.** One camera, one stop, one bus, 84 seconds.
- **There is no separate test set.** The rules were written while looking at this recording, so zero error on seven counts is a description, not a prediction. What can be checked is that the result does not hang on finely tuned values: moving any of ten thresholds by 25 % keeps the clear-view error at or below 0.14 ([`scripts/sensitivity.py`](scripts/sensitivity.py)).
- **Behind the bus it still undercounts**, by 0.9 people on average. Some heads are not detected at all.
- **Clothes are weak evidence.** Two people dressed alike would be confused.

The next useful step is a second recording on another day, labelled before running anything on it.

## Use it on another camera

1. Copy `config/scene.toml` and draw your two zones, in pixels: where people wait and where the bus stops.
2. `pip install '.[detect]'`, then `busstop detect video.mp4 --scene your.toml --cache your.json.gz`. On two CPU cores this takes about 1.5 seconds per frame.
3. `busstop calibrate` fits how tall people look; copy the two numbers into your file.
4. `busstop count --scene your.toml --cache your.json.gz`.

## Privacy

The recording shows real people in a real street, so it is not here. The clip in `demo/` has heads, vehicles, shop fronts and the stop's number blurred before anything is drawn on it, and carries no metadata. CI rejects any other video. Details in [`docs/privacy.md`](docs/privacy.md).

## Repository

```
config/    zones and thresholds
data/      cached detections, hand labels, published scores
demo/      the web demo (static files)
scripts/   GIF recorder and sensitivity check
src/       the busstop package
tests/     synthetic scenes; no real footage
```

`make check` runs the linter, the type checker and the tests.

## Licence and credits

AGPL-3.0, because the detections come from [Ultralytics YOLO26](https://docs.ultralytics.com/models/yolo26/), which uses that licence. The weights are downloaded, not included. Tracking follows [ByteTrack](https://arxiv.org/abs/2110.06864) (Zhang et al., ECCV 2022). The demo uses the [Overpass](https://overpassfont.org) typeface (SIL Open Font License).

Mario Cobreros del Caz recorded and labelled the video and built the original system: detection, tracking, the counting rules and recognition by colour. This repository, its refinements and the demo were built on top of it with Claude.
