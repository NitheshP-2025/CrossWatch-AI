# CrossWatch Live

Software that turns phone or CCTV video of an unsignalised crossing into **live alerts for a marshal**
when a fast vehicle threatens people, and into a **ready-to-submit fix package** whose effect is tested afterwards.
Built for Road Safety Hackathon 2027, "Protecting Two-Wheeler Riders and Pedestrians".

> **Honesty box.** This is a significantly better *combination*, not a new concept (video near-miss analysis, visibility
> obstruction studies, occlusion-aware risk and AI crossing lights all exist). Everything in `data/sim/` and
> `data/sample_clip.mp4` is **SIMULATED**. Numbers from simulation measure perception noise only and must be reported
> separately from real, hand-labelled results. No real-footage accuracy is claimed until you add it.

## Quick start (no GPU, no internet, no YOLO needed)
```bash
pip install -r requirements.txt -r requirements-dev.txt
make all          # sim -> run -> validate -> fixpack -> tests
make serve        # marshal page http://<laptop-ip>:8000/  dashboard /dash  (replays the demo clip live)
```
Outputs: `out/report.md|json` (KPIs), `out/events.db` (events only, no frames), `out/fixpack/` (plan.png, quantities.csv,
letter_en.md, letter_ta.html), `eval/results.json`, `eval/shadow_sweep.csv`.

## Real footage
```bash
pip install -r requirements-yolo.txt
python -m src.cli run my_clip.mp4 --calib data/calib_mysite.json --save-tracks data/real/my_clip.tracks.json
```
1. **Calibrate:** copy `data/calib_siteA.json`; set 4 `image_points` (pixels) and their `world_points` (metres, x along the
   direction of travel toward the crosswalk, y across the road), then the crosswalk, waiting-zone and `lane_edges` polygons.
   Verify with `calibrate.check_known_distance` against a tape-measured distance. Vehicles must travel toward +x.
2. **Auto-rickshaws** are not a COCO class: use fine-tuned weights with an `auto`/`autorickshaw` class (`--model`).
3. **Hand-label ~40 events** into a CSV with the columns of `eval/labels.csv`, then
   `python -m eval.validate --clips data/real --labels eval/labels_real.csv --tag REAL`.
4. **Shadow mode first:** `python -m eval.replay_shadow --clips data/real` logs what *would* fire, nothing is sent; pick thresholds
   from the false-alarms-per-hour table before any marshal sees an alert.
5. Pilot sizing: `python -m src.pilot_planner --baseline 8 --reduction 0.5` -> "needs 6 sessions" before and after.

## Layout
```
src/detect_track.py   YOLO-nano + ByteTrack (ultralytics, optional) -> tracks JSON; visibility score
src/calibrate.py      4-point homography, speed uncertainty, known-distance check
src/occlusion.py      rider-eye blind zones (line of sight with heights) [eye 1.2 m ASSUMPTION]
src/rules.py          R1 over-speed with people, R2 blocked view, R3 multiple threat (a = v^2/2d), low-confidence muting
src/conflicts.py      post-encroachment time (near-miss if PET < 1.5 s [ASSUMPTION])
src/pipeline.py       detections -> ground objects -> rules -> KPI accumulators
src/alerts.py         dispatcher, cooldown, SQLite events (+ optional webhook; needs internet)
src/report.py         KPIs: near-misses/100 crossings, p85 speed, yield rate, step-outs, hidden share, reach
src/fixpack/          plan.png, quantities.csv, English letter, Tamil letter (machine-drafted: have it reviewed)
src/pilot_planner.py  Poisson power analysis + rate-ratio CI for the before/after pilot
src/sim.py            SIMULATED scenarios, labels and demo clip
eval/                 validate.py (precision/recall/false alarms per hour/speed error), replay_shadow.py
app/                  stdlib web server: marshal page (phone) + dashboard, works offline on laptop Wi-Fi
tests/                geometry, calibration, rules, occlusion, pipeline, planner
```

## Marshal screen
One banner with reason code, speed ± error and a Dismiss button; dismissals are logged as false alarms. In glare/dark/
occluded or high-speed-error conditions the system sends **no alert** and shows "low confidence".

## Guardrails (built in)
No fines or notices (output is a lead for the road authority, who acts through its own authorised devices; ask a legal reviewer).
Events not frames; no face recognition; plates not read; raw video should be deleted after processing; put a "video analytics
in use" sign on site. Filming and live use need the road owner's permission. Never stage near-collisions; use recorded or
simulated footage. Children get warnings only through the marshal. Check DPDP obligations with a legal reviewer.

## Known limits
Latency (target ~1 s) and compute cost per video-hour are **not measured** on real hardware: measure them in your build.
Only vehicles travelling toward +x are modelled; the default rule thresholds are assumptions to calibrate per site.
YOLO/ByteTrack path is untested here on real footage (the simulated clip uses pre-computed tracks).
