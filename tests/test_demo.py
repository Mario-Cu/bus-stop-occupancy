"""The demo repeats the counting rule in JavaScript. Both must agree."""

from __future__ import annotations

import json
import re
import shutil
import subprocess
from pathlib import Path

import pytest

DEMO = Path(__file__).parent.parent / "demo"
SCRIPT = """
const { recount } = require("./counter.js");
const data = JSON.parse(require("fs").readFileSync("data.json"));
console.log(JSON.stringify(recount(data, data.zone).map((s) => s.size)));
"""


@pytest.mark.skipif(shutil.which("node") is None, reason="needs Node.js")
def test_browser_and_python_count_the_same() -> None:
    out = subprocess.run(
        ["node", "-e", SCRIPT], cwd=DEMO, check=True, capture_output=True, text=True
    )
    browser = json.loads(out.stdout)
    data = json.loads((DEMO / "data.json").read_text())
    python = [frame["n"] for frame in data["frames"]]
    differences = [abs(a - b) for a, b in zip(browser, python, strict=True)]
    # The browser works at half the frame rate, so changes can land a few frames apart.
    assert max(differences) <= 1
    assert sum(d == 0 for d in differences) / len(differences) > 0.95


def test_the_clip_carries_no_metadata_about_the_place_or_the_phone() -> None:
    head = (DEMO / "clip.mp4").read_bytes().lower()
    for word in (b"location", b"google", b"android"):
        assert word not in head
    assert re.search(rb"[+-]\d{1,2}\.\d{3,}[+-]\d{1,3}\.\d{3,}", head) is None  # GPS, ISO 6709
