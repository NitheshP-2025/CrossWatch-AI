"""Alert dispatcher: SQLite event store (events only, never frames) + optional webhook."""
from __future__ import annotations
import json
import os
import sqlite3
import time
import urllib.request
from typing import Optional

SCHEMA = """CREATE TABLE IF NOT EXISTS events(
 id INTEGER PRIMARY KEY AUTOINCREMENT, wall_ts REAL, t_video REAL, clip TEXT, kind TEXT, rule TEXT,
 reason TEXT, ids TEXT, speed_kmh REAL, speed_err REAL, confidence REAL, detail TEXT,
 dismissed INTEGER DEFAULT 0, false_alarm INTEGER DEFAULT 0)"""


class Cooldown:
    def __init__(self, seconds: float):
        self.s, self.last = seconds, {}

    def ready(self, key, t: float) -> bool:
        if key in self.last and t - self.last[key] < self.s:
            return False
        self.last[key] = t
        return True


class Dispatcher:
    def __init__(self, db_path: str = "events.db", clip: str = "live", webhook: Optional[str] = None,
                 reset: bool = False):
        self.db, self.clip = db_path, clip
        self.webhook = webhook or os.environ.get("CROSSWATCH_WEBHOOK")  # optional, needs internet
        if reset and os.path.exists(db_path):
            os.remove(db_path)
        with self._c() as c:
            c.execute(SCHEMA)

    def _c(self):
        return sqlite3.connect(self.db, timeout=5)

    def log(self, kind, rule, t, reason, ids=(), speed=0.0, err=0.0, conf=0.0, detail=None) -> int:
        with self._c() as c:
            cur = c.execute(
                "INSERT INTO events(wall_ts,t_video,clip,kind,rule,reason,ids,speed_kmh,speed_err,confidence,detail)"
                " VALUES(?,?,?,?,?,?,?,?,?,?,?)",
                (time.time(), t, self.clip, kind, rule, reason, json.dumps(list(ids)), speed, err, conf,
                 json.dumps(detail or {})))
            return cur.lastrowid

    def send(self, a) -> int:
        kind = "lowconf" if a.muted else "alert"
        eid = self.log(kind, a.rule, a.t, a.reason, a.ids, a.speed_kmh, a.speed_err_kmh, a.confidence, a.detail)
        if self.webhook and not a.muted:
            try:
                req = urllib.request.Request(self.webhook, json.dumps({"text": f"[{a.rule}] {a.reason}"}).encode(),
                                             {"Content-Type": "application/json"})
                urllib.request.urlopen(req, timeout=2)
            except Exception:
                pass  # offline is fine: the local marshal page is the primary channel
        return eid

    def _rows(self, sql, args=()):
        with self._c() as c:
            c.row_factory = sqlite3.Row
            return [dict(r) for r in c.execute(sql, args).fetchall()]

    def fetch_since(self, last_id: int):
        return self._rows("SELECT * FROM events WHERE kind='alert' AND id>? AND dismissed=0 ORDER BY id", (last_id,))

    def dismiss(self, eid: int):
        with self._c() as c:
            c.execute("UPDATE events SET dismissed=1, false_alarm=1 WHERE id=?", (eid,))

    def recent(self, n=20):
        return self._rows("SELECT * FROM events ORDER BY id DESC LIMIT ?", (n,))

    def counts(self):
        return self._rows("SELECT kind, rule, COUNT(*) n, SUM(false_alarm) false_alarms FROM events GROUP BY kind, rule")

    def lowconf_recent(self, secs=10.0) -> bool:
        r = self._rows("SELECT COUNT(*) n FROM events WHERE kind='lowconf' AND wall_ts>?", (time.time() - secs,))
        return r[0]["n"] > 0
