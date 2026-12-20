"""Validate the system against labels (hand labels for real clips, oracle labels for simulated clips).

Label CSV columns: clip,rule,t_start,t_end,true_speed_kmh,main_track_id,duration_s
  - one row per hazard (rule in R1/R2/R3); a clip with no hazard has a single row with rule=NONE.
  - true_speed_kmh / main_track_id optional: used for the speed-error figure (e.g. radar gun / known-speed test runs).
Tracks files: <clips>/<clip>.tracks.json (from `python -m src.cli run <video> --save-tracks` or src.sim).

Usage: python -m eval.validate --clips data/sim --labels eval/labels.csv --tag SIMULATED
"""
from __future__ import annotations
import argparse
import csv
import json
import os
from collections import defaultdict
import numpy as np
from src.calibrate import load_calib
from src.detect_track import load_tracks_json
from src.pipeline import objs_from_detections, run
from src.rules import RuleConfig, Scene

TOL_S = 1.0


def validate(clips_dir, labels_path, calib_path, tag, cfg_over=None):
    calib = load_calib(calib_path)
    scene, cfg = Scene(calib.scene), RuleConfig.from_dict({**calib.rules, **(cfg_over or {})})
    labels = defaultdict(list)
    meta = {}
    for r in csv.DictReader(open(labels_path)):
        meta[r["clip"]] = r
        if r["rule"] != "NONE":
            labels[r["clip"]].append(r)
    tp = defaultdict(int); fp = defaultdict(int); fn = defaultdict(int)
    speed_err, hours, lat = [], 0.0, []
    for clip in meta:
        data = load_tracks_json(os.path.join(clips_dir, clip + ".tracks.json"))
        res = run(objs_from_detections(data["frames"], calib), scene, cfg)
        hours += float(meta[clip].get("duration_s") or res.duration_s) / 3600
        used = set()
        for lab in labels[clip]:
            a, b = float(lab["t_start"]) - TOL_S, float(lab["t_end"]) + TOL_S
            hits = [i for i, x in enumerate(res.alerts) if x.rule == lab["rule"] and a <= x.t <= b]
            if hits:
                tp[lab["rule"]] += 1
                used.update(hits)
                lat.append(res.alerts[hits[0]].t - float(lab["t_start"]))
            else:
                fn[lab["rule"]] += 1
        for i, x in enumerate(res.alerts):
            if i not in used:
                fp[x.rule] += 1
        m = meta[clip]
        if m.get("true_speed_kmh") and m.get("main_track_id"):
            est = res.speed_by_track().get(int(m["main_track_id"]))
            if est is not None:
                speed_err.append(est - float(m["true_speed_kmh"]))
    rules = sorted(set(tp) | set(fp) | set(fn))
    out = {"tag": tag, "clips": len(meta), "hours": round(hours, 4), "per_rule": {}, "tolerance_s": TOL_S}
    for r in rules:
        p = tp[r] / (tp[r] + fp[r]) if tp[r] + fp[r] else None
        q = tp[r] / (tp[r] + fn[r]) if tp[r] + fn[r] else None
        out["per_rule"][r] = {"tp": tp[r], "fp": fp[r], "fn": fn[r],
                              "precision": None if p is None else round(p, 3), "recall": None if q is None else round(q, 3)}
    T, F, N = sum(tp.values()), sum(fp.values()), sum(fn.values())
    out["overall"] = {"precision": round(T / (T + F), 3) if T + F else None, "recall": round(T / (T + N), 3) if T + N else None}
    out["false_alarms_per_hour"] = round(F / hours, 1) if hours else None
    if speed_err:
        out["speed_mae_kmh"] = round(float(np.mean(np.abs(speed_err))), 2)
        out["speed_bias_kmh"] = round(float(np.mean(speed_err)), 2)
        out["speed_p95_abs_err_kmh"] = round(float(np.percentile(np.abs(speed_err), 95)), 2)
    out["median_alert_lag_s_after_label_start"] = round(float(np.median(lat)), 2) if lat else None
    if tag.upper().startswith("SIM"):
        out["warning"] = ("SIMULATED clips with oracle labels (same rules on noise-free truth): measures perception "
                          "noise only. Report separately from real, hand-labelled results.")
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--clips", default="data/sim")
    ap.add_argument("--labels", default="eval/labels.csv")
    ap.add_argument("--calib", default="data/calib_siteA.json")
    ap.add_argument("--tag", default="SIMULATED")
    ap.add_argument("--out", default="eval/results.json")
    a = ap.parse_args()
    r = validate(a.clips, a.labels, a.calib, a.tag)
    json.dump(r, open(a.out, "w"), indent=1)
    print(json.dumps(r, indent=1))
