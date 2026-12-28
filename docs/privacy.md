# Privacy

The original recording is a public street with people who did not ask to be in it. It is never committed, not even to a branch. This is what stands between it and the published clip.

| What | How it is hidden |
|---|---|
| Heads | Blurred for every person detected with a score of 0.1 or more, using both detection passes. Held two frames either side, and interpolated when a person is missed for up to 1.5 s |
| Vehicles other than the bus | Blurred whole: plates, drivers and company names. Held three frames either side |
| Front of the bus | Line number, driver, logos and plate. Its position comes from the rear of the bus and its known length, so a lamp post in front does not uncover it |
| Shop fronts and stop number | Fixed regions, defined in `config/scene.toml` |
| Metadata | Removed. The phone had written GPS coordinates into the file; a test checks the clip |

The picture is also cropped to half of the original and shrunk to 70 % before blurring.

`data/detections.json.gz` holds outlines, boxes and colour histograms. It contains no pixels.

**What this does not solve.** Someone who knows the street can still recognise it, and someone who knows what a person wore that day might recognise them. If you appear in the clip and want it removed, open an issue.

Before publishing a new clip, watch all of it. The first version of this one left the front of a car uncovered in a few frames, and only looking at it showed that.
