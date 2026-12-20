"""Local web server (stdlib only, works with no internet): marshal alert page + dashboard.
The marshal's phone joins the laptop's Wi-Fi/hotspot and opens http://<laptop-ip>:8000/
"""
from __future__ import annotations
import json
import os
import socket
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

HERE = os.path.dirname(os.path.abspath(__file__))

DASH = """<!doctype html><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1">
<title>CrossWatch dashboard</title><style>body{font-family:system-ui;margin:1em;max-width:900px}td,th{padding:4px 10px;border-bottom:1px solid #ddd;text-align:left}
.lowconf{color:#888}</style><h2>CrossWatch dashboard</h2><div id=c></div><table id=t></table>
<script>async function r(){try{const j=await (await fetch('/api/summary')).json();
document.getElementById('c').innerHTML=j.counts.map(x=>`<b>${x.kind}/${x.rule}</b>: ${x.n} (dismissed as false alarm: ${x.false_alarms||0})`).join(' &nbsp;|&nbsp; ');
document.getElementById('t').innerHTML='<tr><th>id<th>t(s)<th>kind<th>rule<th>reason</tr>'+j.recent.map(e=>`<tr class=${e.kind}><td>${e.id}<td>${e.t_video.toFixed(1)}<td>${e.kind}<td>${e.rule}<td>${e.reason}</tr>`).join('')}catch(e){}}
r();setInterval(r,2000)</script>"""


def make_handler(disp):
    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):  # quiet
            pass

        def _send(self, body, ctype="application/json", code=200):
            b = body.encode() if isinstance(body, str) else body
            self.send_response(code)
            self.send_header("Content-Type", ctype + "; charset=utf-8")
            self.send_header("Content-Length", str(len(b)))
            self.end_headers()
            self.wfile.write(b)

        def do_GET(self):
            u = urlparse(self.path)
            if u.path == "/":
                self._send(open(os.path.join(HERE, "marshal_page", "index.html"), "rb").read(), "text/html")
            elif u.path == "/dash":
                self._send(DASH, "text/html")
            elif u.path == "/api/alerts":
                since = int(parse_qs(u.query).get("since", ["0"])[0])
                self._send(json.dumps({"alerts": disp.fetch_since(since), "lowconf": disp.lowconf_recent()}))
            elif u.path == "/api/summary":
                self._send(json.dumps({"counts": disp.counts(), "recent": disp.recent(20)}))
            else:
                self._send("not found", "text/plain", 404)

        def do_POST(self):
            if self.path == "/api/dismiss":
                n = int(self.headers.get("Content-Length", 0))
                disp.dismiss(int(json.loads(self.rfile.read(n))["id"]))  # logged as a false alarm
                self._send('{"ok":true}')
            else:
                self._send("not found", "text/plain", 404)
    return H


def serve(db, port=8000, replay=None, calib="data/calib_siteA.json", loop=False):
    from src.alerts import Dispatcher
    from src.calibrate import load_calib
    from src.detect_track import load_tracks_json
    from src.pipeline import objs_from_detections, run
    from src.rules import RuleConfig, Scene
    disp = Dispatcher(db, clip=os.path.basename(replay or "live"), reset=bool(replay))
    if replay:
        c = load_calib(calib)

        def feed():
            while True:
                data = load_tracks_json(replay)
                run(objs_from_detections(data["frames"], c), Scene(c.scene), RuleConfig.from_dict(c.rules), disp, realtime=True)
                if not loop:
                    break
        threading.Thread(target=feed, daemon=True).start()
    try:
        ip = socket.gethostbyname(socket.gethostname())
    except OSError:
        ip = "<laptop-ip>"
    print(f"Marshal page: http://{ip}:{port}/   Dashboard: http://{ip}:{port}/dash   (no internet needed)")
    ThreadingHTTPServer(("0.0.0.0", port), make_handler(disp)).serve_forever()
