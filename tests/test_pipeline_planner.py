import json
from eval.validate import validate
from src.calibrate import load_calib
from src.detect_track import load_tracks_json
from src.pilot_planner import rate_ratio_ci, sessions_needed
from src.pipeline import objs_from_detections, run
from src.rules import RuleConfig, Scene


def test_sample_clip_fires_all_rules():
    c = load_calib("data/calib_siteA.json")
    d = load_tracks_json("data/sample_clip.tracks.json")
    r = run(objs_from_detections(d["frames"], c), Scene(c.scene), RuleConfig.from_dict(c.rules))
    assert {a.rule for a in r.alerts} == {"R1", "R2", "R3"} and len(r.stepouts) >= 1


def test_validation_on_simulation_is_sane():
    out = validate("data/sim", "eval/labels.csv", "data/calib_siteA.json", "SIMULATED")
    assert out["overall"]["recall"] >= 0.9 and out["overall"]["precision"] >= 0.9
    assert out["speed_mae_kmh"] < 3 and "warning" in out


def test_pilot_planner():
    assert sessions_needed(8, 0.5) == 6
    rr, lo, hi = rate_ratio_ci(40, 10, 20, 10)
    assert lo < rr < hi and abs(rr - 0.5) < 1e-9
