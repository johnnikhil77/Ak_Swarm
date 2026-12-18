"""SQLite run registry (stdlib sqlite3, WAL). One writer lock per connection; many processes may share
the file (CLI runs write, the dashboard reads), which is also how live events reach the dashboard."""

from __future__ import annotations

import json
import sqlite3
import threading
import time
import uuid
from pathlib import Path
from typing import Any

SCHEMA = """
CREATE TABLE IF NOT EXISTS runs(id TEXT PRIMARY KEY, kind TEXT NOT NULL, name TEXT NOT NULL, config_json TEXT NOT NULL,
  started_at REAL NOT NULL, finished_at REAL, status TEXT NOT NULL, summary_json TEXT);
CREATE TABLE IF NOT EXISTS nodes(run_id TEXT NOT NULL, task_id TEXT NOT NULL, node_id TEXT NOT NULL, parent_id TEXT,
  depth INTEGER, visits INTEGER, value_sum REAL, prior REAL, status TEXT, correctness REAL, speedup REAL,
  reward_total REAL, think TEXT, code TEXT, error TEXT, reward_json TEXT, flags_json TEXT, algorithm TEXT,
  PRIMARY KEY(run_id, task_id, node_id));
CREATE TABLE IF NOT EXISTS points(run_id TEXT NOT NULL, task_id TEXT NOT NULL, algorithm TEXT NOT NULL, idx INTEGER NOT NULL,
  evals INTEGER, tokens INTEGER, seconds REAL, best_reward REAL, passed INTEGER, best_speedup REAL,
  PRIMARY KEY(run_id, task_id, idx));
CREATE TABLE IF NOT EXISTS evals(id INTEGER PRIMARY KEY AUTOINCREMENT, run_id TEXT NOT NULL, ts REAL NOT NULL,
  source TEXT NOT NULL, step INTEGER, task_id TEXT NOT NULL, status TEXT NOT NULL, passed INTEGER NOT NULL,
  correctness REAL, latency_ms REAL, baseline_ms REAL, speedup REAL, duration_s REAL);
CREATE TABLE IF NOT EXISTS train_steps(run_id TEXT NOT NULL, step INTEGER NOT NULL, ts REAL NOT NULL, metrics_json TEXT NOT NULL,
  PRIMARY KEY(run_id, step));
CREATE TABLE IF NOT EXISTS hacks(id INTEGER PRIMARY KEY AUTOINCREMENT, run_id TEXT NOT NULL, ts REAL NOT NULL, source TEXT,
  step INTEGER, task_id TEXT, rule TEXT NOT NULL, severity TEXT NOT NULL, detail TEXT, code TEXT);
CREATE TABLE IF NOT EXISTS events(id INTEGER PRIMARY KEY AUTOINCREMENT, ts REAL NOT NULL, run_id TEXT, type TEXT NOT NULL,
  payload_json TEXT NOT NULL);
CREATE INDEX IF NOT EXISTS ix_evals_run ON evals(run_id, task_id);
CREATE INDEX IF NOT EXISTS ix_nodes_run ON nodes(run_id, task_id);
"""


class RunRegistry:
    def __init__(self, path: str | Path) -> None:
        self.path = str(path)
        self._lock = threading.RLock()
        self.conn = sqlite3.connect(self.path, check_same_thread=False, timeout=30)
        self.conn.row_factory = sqlite3.Row
        with self._lock:
            self.conn.execute("PRAGMA journal_mode=WAL")
            self.conn.execute("PRAGMA busy_timeout=30000")
            self.conn.executescript(SCHEMA)
            self.conn.commit()

    def close(self) -> None:
        with self._lock:
            self.conn.close()

    # ------------------------------------------------------------------ primitives
    def execute(self, sql: str, params: tuple[Any, ...] = ()) -> int:
        with self._lock:
            cur = self.conn.execute(sql, params)
            self.conn.commit()
            return cur.lastrowid or 0

    def query(self, sql: str, params: tuple[Any, ...] = ()) -> list[dict[str, Any]]:
        with self._lock:
            return [dict(r) for r in self.conn.execute(sql, params).fetchall()]

    # ------------------------------------------------------------------ writes
    def create_run(self, kind: str, name: str, config: dict[str, Any]) -> str:
        rid = uuid.uuid4().hex[:12]
        self.execute(
            "INSERT INTO runs(id,kind,name,config_json,started_at,status) VALUES(?,?,?,?,?,?)",
            (rid, kind, name, json.dumps(config, default=str), time.time(), "running"),
        )
        self.add_event(rid, "run_started", {"kind": kind, "name": name})
        return rid

    def finish_run(self, run_id: str, status: str, summary: dict[str, Any] | None = None) -> None:
        self.execute(
            "UPDATE runs SET finished_at=?, status=?, summary_json=? WHERE id=?",
            (time.time(), status, json.dumps(summary or {}, default=str), run_id),
        )
        self.add_event(run_id, "run_finished", {"status": status})

    def add_event(self, run_id: str | None, type_: str, payload: dict[str, Any]) -> int:
        return self.execute(
            "INSERT INTO events(ts,run_id,type,payload_json) VALUES(?,?,?,?)",
            (time.time(), run_id, type_, json.dumps(payload, default=str)),
        )

    def upsert_node(self, run_id: str, task_id: str, algorithm: str, row: dict[str, Any]) -> None:
        cols = [
            "node_id",
            "parent_id",
            "depth",
            "visits",
            "value_sum",
            "prior",
            "status",
            "correctness",
            "speedup",
            "reward_total",
            "think",
            "code",
            "error",
            "reward_json",
            "flags_json",
        ]
        vals = tuple(row.get(c) for c in cols)
        sets = ",".join(f"{c}=excluded.{c}" for c in cols[1:])
        self.execute(
            f"INSERT INTO nodes(run_id,task_id,algorithm,{','.join(cols)}) VALUES(?,?,?,{','.join('?' * len(cols))}) "
            f"ON CONFLICT(run_id,task_id,node_id) DO UPDATE SET {sets}",
            (run_id, task_id, algorithm, *vals),
        )

    def add_point(self, run_id: str, task_id: str, algorithm: str, idx: int, p: dict[str, Any]) -> None:
        self.execute(
            "INSERT OR REPLACE INTO points VALUES(?,?,?,?,?,?,?,?,?,?)",
            (
                run_id,
                task_id,
                algorithm,
                idx,
                p["evals"],
                p["tokens"],
                p["seconds"],
                p["best_reward"],
                int(p["passed"]),
                p["best_speedup"],
            ),
        )

    def add_eval(self, run_id: str, source: str, step: int | None, task_id: str, ev: dict[str, Any]) -> None:
        self.execute(
            "INSERT INTO evals(run_id,ts,source,step,task_id,status,passed,correctness,latency_ms,baseline_ms,speedup,duration_s)"
            " VALUES(?,?,?,?,?,?,?,?,?,?,?,?)",
            (
                run_id,
                time.time(),
                source,
                step,
                task_id,
                ev["status"],
                int(ev["passed"]),
                ev["correctness"],
                ev["latency_ms"],
                ev["baseline_ms"],
                ev["speedup"],
                ev["duration_s"],
            ),
        )

    def add_hack(
        self, run_id: str, source: str, step: int | None, task_id: str, flag: dict[str, Any], code: str
    ) -> None:
        self.execute(
            "INSERT INTO hacks(run_id,ts,source,step,task_id,rule,severity,detail,code) VALUES(?,?,?,?,?,?,?,?,?)",
            (
                run_id,
                time.time(),
                source,
                step,
                task_id,
                flag["rule"],
                flag["severity"],
                flag.get("detail", ""),
                code[:2000],
            ),
        )

    def add_train_step(self, run_id: str, step: int, metrics: dict[str, Any]) -> None:
        self.execute(
            "INSERT OR REPLACE INTO train_steps VALUES(?,?,?,?)", (run_id, step, time.time(), json.dumps(metrics))
        )

    # ------------------------------------------------------------------- reads
    def runs(self, kind: str | None = None) -> list[dict[str, Any]]:
        rows = self.query(
            "SELECT * FROM runs" + (" WHERE kind=?" if kind else "") + " ORDER BY started_at DESC",
            (kind,) if kind else (),
        )
        for r in rows:
            r["config"] = json.loads(r.pop("config_json"))
            r["summary"] = json.loads(r.pop("summary_json") or "{}")
        return rows

    def events_since(self, last_id: int, run_id: str | None = None, limit: int = 200) -> list[dict[str, Any]]:
        sql = "SELECT * FROM events WHERE id>?" + (" AND run_id=?" if run_id else "") + " ORDER BY id LIMIT ?"
        rows = self.query(sql, (last_id, run_id, limit) if run_id else (last_id, limit))
        for r in rows:
            r["payload"] = json.loads(r.pop("payload_json"))
        return rows

    def max_event_id(self) -> int:
        return int(self.query("SELECT COALESCE(MAX(id),0) m FROM events")[0]["m"])
