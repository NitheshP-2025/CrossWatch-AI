"""KPIs and report (JSON + Markdown) from a pipeline Result."""
from __future__ import annotations
import csv
import json
import os
import numpy as np


def _reach(alerts, shifts_csv):
    """Share of alerts that happened while a marshal was on shift (video-time windows start_s,end_s)."""
    if not shifts_csv or not alerts:
        return None
    wins = [(float(r["start_s"]), float(r["end_s"])) for r in csv.DictReader(open(shifts_csv))]
    return sum(any(a <= x.t <= b for a, b in wins) for x in alerts) / len(alerts)


def kpis(res, cfg, shifts_csv=None) -> dict:
    n_cross = len(res.crossing_ids)
    nm = [c for c in res.conflicts if c["near_miss"]]
    arr = [a["speed"] for a in res.arrivals if a["err"] <= cfg.max_speed_err_kmh]
    ped_arr = [a for a in res.arrivals if a["ped_present"]]
    hours = max(res.duration_s, 1e-9) / 3600.0
    by_rule = {}
    for a in res.alerts:
        by_rule[a.rule] = by_rule.get(a.rule, 0) + 1
    return {
        "video_duration_s": round(res.duration_s, 1),
        "crossing_events": n_cross,
        "near_misses": len(nm),
        "near_misses_per_100_crossings": round(100 * len(nm) / n_cross, 1) if n_cross else None,
        "pet_threshold_s": cfg.pet_thr_s,
        "p85_arrival_speed_kmh": round(float(np.percentile(arr, 85)), 1) if arr else None,
        "yield_rate": round(sum(a["speed"] < 10 for a in ped_arr) / len(ped_arr), 2) if ped_arr else None,
        "hidden_zone_stepouts": len(res.stepouts),
        "hidden_waiting_share": round(res.hidden_wait_frames / res.wait_frames, 2) if res.wait_frames else None,
        "alerts_by_rule": by_rule,
        "alerts_per_hour": round(len(res.alerts) / hours, 1),
        "low_confidence_suppressed": len(res.muted),
        "processing_wall_s": round(res.wall_s, 2),
        "realtime_factor": round(res.duration_s / res.wall_s, 1) if res.wall_s > 0 else None,
        "reach": _reach(res.alerts, shifts_csv),
        "note": "Time saved vs manual coding must be measured: time a person coding the same clips by hand.",
    }


def write_report(res, cfg, outdir: str, shifts_csv=None, label="") -> dict:
    os.makedirs(outdir, exist_ok=True)
    k = kpis(res, cfg, shifts_csv)
    data = {"label": label, "kpis": k, "stepout_points": [(s["x"], s["y"]) for s in res.stepouts],
            "nearmiss_points": [(c["x"], c["y"]) for c in res.conflicts if c["near_miss"]],
            "alerts": [{"t": a.t, "rule": a.rule, "reason": a.reason, "speed": a.speed_kmh,
                        "err": a.speed_err_kmh, "conf": a.confidence} for a in res.alerts],
            "conflicts": res.conflicts}
    json.dump(data, open(os.path.join(outdir, "report.json"), "w"), indent=1)
    lines = [f"# CrossWatch report {label}", ""] + [f"- **{a}**: {b}" for a, b in k.items()]
    lines += ["", "## Alerts", ""] + [f"- t={a['t']:.1f}s {a['rule']}: {a['reason']}" for a in data["alerts"]]
    open(os.path.join(outdir, "report.md"), "w").write("\n".join(lines) + "\n")
    return data
