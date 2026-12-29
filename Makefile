PY ?= python3
VENV := .venv
BIN := $(VENV)/bin
VIDEO ?= private/video.mp4

.PHONY: setup check evaluate count demo serve gif detect clip

setup: $(BIN)/busstop          ## Create the environment

$(BIN)/busstop: pyproject.toml
	$(PY) -m venv $(VENV)
	$(BIN)/pip install -q -e '.[dev]'
	touch $@

check: setup                   ## Lint, types and tests
	$(BIN)/ruff format --check .
	$(BIN)/ruff check .
	$(BIN)/mypy
	$(BIN)/python -m pytest --cov=busstop --cov-report=term

evaluate: setup                ## Reproduce the table in the README
	$(BIN)/busstop evaluate --against config/coursework.toml

count: setup                   ## List every person and bus
	$(BIN)/busstop count

demo: setup                    ## Rebuild the data the web demo reads
	$(BIN)/busstop demo demo/data.json

serve: setup                   ## Open the demo at http://localhost:8000
	$(BIN)/python -m http.server --directory demo 8000

gif: demo                      ## Record the demo with headless Chrome
	cd scripts && npm install --silent
	node scripts/record_demo.mjs

# These two need the original recording, which is not in the repository.
detect: setup
	$(BIN)/pip install -q -e '.[detect]'
	$(BIN)/busstop detect $(VIDEO) --start 7

clip: setup
	$(BIN)/busstop anonymize $(VIDEO) demo/clip.mp4
	ffmpeg -v error -y -i demo/clip.mp4 -frames:v 1 -quality 80 demo/poster.webp  # must match the first outlines
