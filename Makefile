PY ?= python3
.PHONY: install install-yolo sim run validate shadow fixpack pilot serve demo test docker all

install:        ; $(PY) -m pip install -r requirements.txt -r requirements-dev.txt
install-yolo:   ; $(PY) -m pip install -r requirements-yolo.txt
sim:            ; $(PY) -m src.sim --out data/sim --labels eval/labels.csv --sample data/sample_clip.mp4
run:            ; $(PY) -m src.cli run data/sample_clip.mp4
validate:       ; $(PY) -m eval.validate --tag SIMULATED
shadow:         ; $(PY) -m eval.replay_shadow
fixpack: run    ; $(PY) -m src.cli fixpack --team "Team CrossWatch" --authority "[road authority]"
pilot:          ; $(PY) -m src.pilot_planner --baseline 8 --reduction 0.5
serve:          ; $(PY) -m src.cli serve --replay data/sample_clip.tracks.json --loop
test:           ; $(PY) -m pytest -q
docker:         ; docker build -t crosswatch . && docker run --rm -p 8000:8000 crosswatch
# One command: simulate, run, validate, fix pack, test
all: sim run validate fixpack test
