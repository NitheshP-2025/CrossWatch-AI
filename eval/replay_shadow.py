"""Shadow mode: replay recorded tracks through the warning rules WITHOUT alerting anyone,
and sweep thresholds to see alert volume (false-alarm budget) before going live.

Usage: python -m eval.replay_shadow --clips data/sim --calib data/calib_siteA.json
On real footage point --clips at tracks files made from real video; review a sample of the logged alerts by hand.
"""
from __future__ import annotations
import argparse
import csv
import glob
import itertools
from src.calibrate import load_calib
from src.detect_track import load_tracks_json
from src.pipeline import objs_from_detections, run
from src.rules import RuleConfig, Scene


def sweep(clips_dir, calib_path, limits=(20, 25, 30, 35, 40), decels=(2.5, 3.4, 4.5)):
    calib = load_calib(calib_path)
    scene = Scene(calib.scene)
    files = sorted(glob.glob(f"{clips_dir}/*.tracks.json"))
    datas = [load_tracks_json(f) for f in files]
    rows = []
    for lim, dec in itertools.product(limits, decels):
        cfg = RuleConfig.from_dict({**calib.rules, "speed_limit_kmh": lim, "decel_thr": dec})
        n, hrs = {"R1": 0, "R2": 0, "R3": 0, "LOWCONF": 0}, 0.0
        for d in datas:  # dispatcher=None: nothing is sent, events are only counted
            r = run(objs_from_detections(d["frames"], calib), scene, cfg)
            hrs += r.duration_s / 3600
            for a in r.alerts + r.muted:
                n[a.rule] = n.get(a.rule, 0) + 1
        rows.append({"speed_limit_kmh": lim, "decel_thr": dec, "hours": round(hrs, 3),
                     **{f"{k}_per_hour": round(v / hrs, 1) for k, v in n.items()}})
    return rows


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--clips", default="data/sim")
    ap.add_argument("--calib", default="data/calib_siteA.json")
    ap.add_argument("--out", default="eval/shadow_sweep.csv")
    a = ap.parse_args()
    rows = sweep(a.clips, a.calib)
    with open(a.out, "w", newline="") as f:
        w = csv.DictWriter(f, rows[0].keys()); w.writeheader(); w.writerows(rows)
    for r in rows:
        print(r)
