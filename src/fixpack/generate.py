"""FixPack: annotated plan, quantities, English + Tamil letter for the road authority.
Quantities are formula-driven [ASSUMPTIONS flagged]; no prices are included. The output is a lead for review, not enforcement."""
from __future__ import annotations
import csv
import json
import os
from datetime import date

PX = 16  # pixels per metre in the plan image
NO_PARK_M = 10.0  # [ASSUMPTION] a UK paper suggests reviewing parking within 10 m of crossings; check the local standard


def findings(report: dict, cfg: dict) -> list:
    k, by = report["kpis"], report["kpis"]["alerts_by_rule"]
    out = []
    if k["hidden_zone_stepouts"] > 0 or by.get("R2", 0) > 0 or (k["hidden_waiting_share"] or 0) > 0:
        out.append({"id": "hidden", "n": max(k["hidden_zone_stepouts"], by.get("R2", 0))})
    if by.get("R1", 0) > 0 or (k["p85_arrival_speed_kmh"] or 0) > cfg.get("speed_limit_kmh", 30):
        out.append({"id": "speed", "n": by.get("R1", 0), "p85": k["p85_arrival_speed_kmh"]})
    if by.get("R3", 0) > 0:
        out.append({"id": "multi", "n": by["R3"]})
    return out


def quantities(found, scene) -> list:
    ids = {f["id"] for f in found}
    lanes = len(scene["lane_edges"]) - 1
    width = scene["lane_edges"][-1] - scene["lane_edges"][0]
    q = []
    if "hidden" in ids:
        q += [["No-parking / no-halting zone on approach kerb", NO_PARK_M, "m", "[ASSUMPTION] 10 m before crossing; verify against local standard"],
              ["Regulatory sign for the zone (start + repeat)", 2, "nos", "one at each end of the zone"]]
    if "speed" in ids:
        q += [["Engineer review of speed management (warning signs, raised crossing, rumble strips)", 1, "review", "type and quantity chosen by the engineer"]]
    if "multi" in ids:
        q += [["Advance stop/yield line across all approach lanes", round(width, 1), "m of marking", f"{lanes} lanes, set back per local standard"],
              ["Engineer review of refuge island / staggered crossing", 1, "review", "optional"]]
    return q


def draw_plan(path, report, scene, found):
    import cv2
    import numpy as np
    x0, x1, y0, y1 = 0, 60, -3, 10
    img = np.full(((y1 - y0) * PX, (x1 - x0) * PX, 3), (235, 235, 235), np.uint8)
    P = lambda x, y: (int((x - x0) * PX), int((y - y0) * PX))
    e = scene["lane_edges"]
    cv2.rectangle(img, P(x0, e[0]), P(x1, e[-1]), (90, 90, 90), -1)
    for y in e[1:-1]:
        cv2.line(img, P(x0, y), P(x1, y), (210, 210, 210), 1)
    cw = scene["crosswalk"]
    for k in range(8):
        xs = min(p[0] for p in cw) + k * 0.5
        cv2.rectangle(img, P(xs, e[0]), P(xs + 0.25, e[-1]), (245, 245, 245), -1)
    for z in scene["waiting_zones"]:
        xs, ys = [p[0] for p in z], [p[1] for p in z]
        cv2.rectangle(img, P(min(xs), min(ys)), P(max(xs), max(ys)), (200, 220, 255), 1)
    cx0 = min(p[0] for p in cw)
    if any(f["id"] == "hidden" for f in found):
        for ya, yb in ((e[0] - 0.4, e[0]), (e[-1], e[-1] + 0.4)):
            cv2.rectangle(img, P(cx0 - NO_PARK_M, ya), P(cx0, yb), (0, 140, 255), -1)
        cv2.putText(img, f"no-parking {NO_PARK_M:.0f} m [assumption]", P(cx0 - NO_PARK_M, e[-1] + 1.3), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 100, 200), 1)
    for x, y in report["stepout_points"]:
        cv2.circle(img, P(x, y), 5, (0, 0, 255), -1)
    for x, y in report["nearmiss_points"]:
        cv2.drawMarker(img, P(x, y), (0, 165, 255), cv2.MARKER_TILTED_CROSS, 14, 2)
    cv2.putText(img, "red dot: hidden-zone step-out | orange x: near-miss (PET)", (10, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (30, 30, 30), 1)
    cv2.imwrite(path, img)


EN = """# Road safety improvement recommendation - {site}

Date: {date}
To: The officer in charge of road maintenance, {authority}
From: {team}

We analysed video of this unsignalised crossing ({hours:.2f} h analysed). Findings:

{finds}

Recommended changes (for engineering review; quantities in quantities.csv):

{recs}

This is a study-based lead for review. It is not used to issue fines or notices, and no individual is identified.
Yours sincerely,
{team}
"""

TA = """<!doctype html><html lang="ta"><head><meta charset="utf-8"><title>பரிந்துரை</title>
<style>body{{font-family:'Noto Sans Tamil','Latha',sans-serif;max-width:720px;margin:2em auto;line-height:1.7}}</style></head><body>
<p><i>Tamil text is machine-drafted: have a native speaker review it before sending.</i></p>
<h2>பொருள்: {site} பாதசாரிகள் கடக்கும் இடத்தில் பாதுகாப்பு மேம்பாட்டுப் பரிந்துரை</h2>
<p>நாள்: {date}<br>பெறுநர்: சாலைப் பராமரிப்புப் பொறுப்பு அதிகாரி, {authority}</p>
<p>ஐயா/அம்மா, வணக்கம்.</p>
<p>இரு சக்கர வாகன ஓட்டிகள் மற்றும் பாதசாரிகளின் பாதுகாப்பிற்காக நடத்தப்பட்ட வீடியோ பகுப்பாய்வில் பின்வரும் நிலைகள் கண்டறியப்பட்டன:</p>
<ul>{finds}</ul>
<p>பரிந்துரைக்கப்படும் மாற்றங்கள்:</p>
<ul>{recs}</ul>
<p>இது ஆய்வு அடிப்படையிலான பரிந்துரை மட்டுமே; இதன் அடிப்படையில் எந்த அபராதமும் விதிக்கப்படாது. இது மனிதர்களால் மதிப்பாய்வு செய்யப்பட வேண்டும்.</p>
<p>நன்றி.<br>தங்கள் உண்மையுள்ள,<br>{team}</p></body></html>
"""

TXT = {
    "hidden": ("Pedestrians stepping out from behind large or parked vehicles that hid the crossing: {n}",
               "பேருந்து, லாரி அல்லது நிறுத்தப்பட்ட வாகனங்களால் கடக்கும் இடம் மறைக்கப்படுவதால் பாதசாரிகள் திடீரெனச் சாலையில் இறங்கும் நிகழ்வுகள்: {n}",
               "Ban parking/halting for {m:.0f} m before the crossing",
               "கடக்கும் இடத்திற்கு முன் {m:.0f} மீ தூரம் வரை வாகன நிறுத்தம் தடை செய்யப்பட வேண்டும்"),
    "speed": ("Vehicles over the speed limit while people were at the crossing: {n} (85th percentile {p85} km/h)",
              "பாதசாரிகள் இருக்கும்போது வரம்புக்கு மேல் வேகத்தில் வந்த வாகனங்கள்: {n}",
              "Review speed management (warning signs, raised crossing, rumble strips)",
              "வேகக் கட்டுப்பாட்டு நடவடிக்கைகளை (எச்சரிக்கை பலகைகள், வேகத் தடுப்புகள்) பொறியாளர் பரிசீலிக்க வேண்டும்"),
    "multi": ("Multiple-threat situations (pedestrian crossing past a stopped vehicle while another approaches in the adjacent lane): {n}",
              "ஒரு வாகனம் நிற்கும்போது அருகிலுள்ள வழித்தடத்தில் வரும் மற்றொரு வாகனத்தால் ஏற்படும் இரட்டை அபாய நிலைகள்: {n}",
              "Add an advance stop/yield line (and review a refuge island)",
              "முன்கூட்டிய நிறுத்தக் கோடு / வழிவிடும் கோடு அமைக்க வேண்டும்"),
}


def make_fixpack(report_path, calib_path, outdir, site=None, authority="[authority]", team="[team]"):
    os.makedirs(outdir, exist_ok=True)
    report = json.load(open(report_path))
    calib = json.load(open(calib_path))
    cfg = calib.get("rules", {})
    found = findings(report, cfg)
    site = site or calib.get("site", "site")
    hours = report["kpis"]["video_duration_s"] / 3600
    en_f, ta_f, en_r, ta_r = [], [], [], []
    for f in found:
        e_f, t_f, e_r, t_r = TXT[f["id"]]
        args = {"n": f["n"], "p85": f.get("p85"), "m": NO_PARK_M}
        en_f.append("- " + e_f.format(**args)); ta_f.append("<li>" + t_f.format(**args) + "</li>")
        en_r.append("- " + e_r.format(**args)); ta_r.append("<li>" + t_r.format(**args) + "</li>")
    fill = dict(site=site, date=date.today().isoformat(), authority=authority, team=team, hours=hours)
    open(os.path.join(outdir, "letter_en.md"), "w").write(EN.format(finds="\n".join(en_f) or "- none", recs="\n".join(en_r) or "- none", **fill))
    open(os.path.join(outdir, "letter_ta.html"), "w", encoding="utf-8").write(TA.format(finds="".join(ta_f), recs="".join(ta_r), **fill))
    with open(os.path.join(outdir, "quantities.csv"), "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(["item", "quantity", "unit", "basis"]); w.writerows(quantities(found, calib["scene"]))
    draw_plan(os.path.join(outdir, "plan.png"), report, calib["scene"], found)
    return found
