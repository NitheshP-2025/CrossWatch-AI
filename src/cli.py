"""CrossWatch command line.  python -m src.cli {sim,run,serve,fixpack,pilot} ..."""
from __future__ import annotations
import argparse
import os
import sys
from .alerts import Dispatcher
from .calibrate import load_calib
from .detect_track import load_tracks_json, run_yolo, save_tracks_json
from .pipeline import objs_from_detections, run
from .report import write_report
from .rules import RuleConfig, Scene


def load_input(path, backend, model):
    side = os.path.splitext(path)[0] + ".tracks.json"
    if path.endswith(".json"):
        return load_tracks_json(path)
    if backend == "sim" or (backend == "auto" and os.path.exists(side)):
        print(f"[info] using pre-computed tracks {side} (simulated clips cannot be detected by YOLO)")
        return load_tracks_json(side)
    return run_yolo(path, model=model)


def cmd_run(a):
    calib = load_calib(a.calib)
    scene, cfg = Scene(calib.scene), RuleConfig.from_dict(calib.rules)
    data = load_input(a.input, a.backend, a.model)
    if a.save_tracks:
        save_tracks_json(data, a.save_tracks)
    disp = Dispatcher(a.db, clip=os.path.basename(a.input), reset=True)
    res = run(objs_from_detections(data["frames"], calib), scene, cfg, disp)
    rep = write_report(res, cfg, a.out, a.shifts, label=f"({data['meta'].get('source', a.input)})")
    print(f"{len(res.alerts)} alerts, {len(res.muted)} low-confidence suppressions, {len(res.stepouts)} step-outs")
    for x in res.alerts:
        print(f"  t={x.t:5.1f}s [{x.rule}] {x.reason}")
    print("KPIs:", rep["kpis"])
    print(f"Report written to {a.out}/report.md")


def cmd_serve(a):
    from app.dashboard import serve
    serve(a.db, a.port, a.replay, a.calib, a.loop)


def cmd_fixpack(a):
    from .fixpack import make_fixpack
    print("findings:", make_fixpack(a.report, a.calib, a.out, a.site, a.authority, a.team))
    print("written to", a.out)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="crosswatch")
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run"); r.add_argument("input"); r.add_argument("--backend", choices=["auto", "yolo", "sim"], default="auto")
    r.add_argument("--model", default="yolov8n.pt"); r.add_argument("--calib", default="data/calib_siteA.json")
    r.add_argument("--db", default="out/events.db"); r.add_argument("--out", default="out")
    r.add_argument("--shifts"); r.add_argument("--save-tracks"); r.set_defaults(f=cmd_run)
    s = sub.add_parser("serve"); s.add_argument("--db", default="out/events.db"); s.add_argument("--port", type=int, default=8000)
    s.add_argument("--replay"); s.add_argument("--loop", action="store_true"); s.add_argument("--calib", default="data/calib_siteA.json")
    s.set_defaults(f=cmd_serve)
    f = sub.add_parser("fixpack"); f.add_argument("--report", default="out/report.json"); f.add_argument("--calib", default="data/calib_siteA.json")
    f.add_argument("--out", default="out/fixpack"); f.add_argument("--site"); f.add_argument("--authority", default="[authority]")
    f.add_argument("--team", default="[team]"); f.set_defaults(f=cmd_fixpack)
    a = ap.parse_args(argv)
    os.makedirs("out", exist_ok=True)
    a.f(a)


if __name__ == "__main__":
    main()
