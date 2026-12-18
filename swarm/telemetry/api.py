"""FastAPI backend: JSON API, Prometheus /metrics, live WebSocket event stream, static dashboard.

Security: the API exposes model reasoning and generated code. It has no authentication; bind it to
localhost (the launcher default) or put it behind your own auth proxy."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Query, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, Response

from swarm.telemetry.analytics import log_histogram, mean_pass_at_k, pareto_frontier, quantile, scaling_curve
from swarm.telemetry.collectors import render_metrics
from swarm.telemetry.db import RunRegistry

STATIC = Path(__file__).parent / "static"


def create_app(db_path: str | Path, poll_interval_s: float = 0.5) -> FastAPI:
    db = RunRegistry(db_path)
    app = FastAPI(title="AK-SWARM telemetry")
    app.state.db = db

    def _run_filter(run_id: str | None, col: str = "run_id") -> tuple[str, tuple[Any, ...]]:
        return (f" AND {col}=?", (run_id,)) if run_id else ("", ())

    @app.get("/", include_in_schema=False)
    def index() -> FileResponse:
        return FileResponse(STATIC / "index.html", headers={"Cache-Control": "no-store"})

    @app.get("/healthz")
    def healthz() -> dict[str, Any]:
        return {"ok": True, "runs": len(db.runs())}

    @app.get("/metrics")
    def metrics() -> Response:
        return Response(render_metrics(db), media_type="text/plain; version=0.0.4; charset=utf-8")

    @app.get("/api/runs")
    def runs(kind: str | None = None) -> list[dict[str, Any]]:
        return db.runs(kind)

    @app.get("/api/passk")
    def passk(run_id: str | None = None, source: str | None = None, ks: str = "1,2,4,8,16") -> dict[str, Any]:
        sql = "SELECT task_id, COUNT(*) n, SUM(passed) c FROM evals WHERE 1=1"
        params: list[Any] = []
        if run_id:
            sql += " AND run_id=?"
            params.append(run_id)
        if source:
            sql += " AND source=?"
            params.append(source)
        rows = db.query(sql + " GROUP BY task_id", tuple(params))
        per_task = {r["task_id"]: (r["n"], int(r["c"] or 0)) for r in rows}
        ks_i = sorted({int(k) for k in ks.split(",") if k.strip().isdigit() and int(k) > 0})
        return {
            "per_task": {t: {"n": n, "c": c} for t, (n, c) in per_task.items()},
            "pass_at_k": {str(k): mean_pass_at_k(per_task, k) for k in ks_i},
            "note": "unbiased estimator assuming i.i.d. samples; exact for Best-of-N/RL rollouts, approximate for tree search",
        }

    @app.get("/api/scaling")
    def scaling(
        x: str = Query("tokens", pattern="^(tokens|evals|seconds)$"), points: int = 40, run_id: str | None = None
    ) -> dict[str, Any]:
        f, p = _run_filter(run_id)
        rows = db.query(
            f"SELECT run_id, task_id, algorithm, {x} AS x, passed FROM points WHERE 1=1{f} ORDER BY run_id, task_id, idx",
            p,
        )
        by_alg: dict[str, dict[tuple[str, str], list[tuple[float, bool]]]] = {}
        for r in rows:
            by_alg.setdefault(r["algorithm"], {}).setdefault((r["run_id"], r["task_id"]), []).append(
                (float(r["x"]), bool(r["passed"]))
            )
        top = max((p[0] for s in by_alg.values() for ser in s.values() for p in ser), default=0.0)
        grid = [top * i / max(points - 1, 1) for i in range(points)] if top else []
        return {"x": x, "curves": {a: scaling_curve(list(s.values()), grid) for a, s in by_alg.items()}}

    @app.get("/api/kernels")
    def kernels(run_id: str | None = None, task_id: str | None = None) -> dict[str, Any]:
        sql = "SELECT step, source, status, passed, speedup, latency_ms FROM evals WHERE step IS NOT NULL"
        f, p = _run_filter(run_id)
        sql += f
        if task_id:
            sql += " AND task_id=?"
            p = (*p, task_id)
        rows = db.query(sql + " ORDER BY step, id", p)
        steps: dict[int, list[dict[str, Any]]] = {}
        for r in rows:
            steps.setdefault(r["step"], []).append(r)
        per_step = []
        for s, rs in sorted(steps.items()):
            sp = [r["speedup"] for r in rs if r["speedup"] is not None]
            lat = [r["latency_ms"] for r in rs if r["latency_ms"] is not None and r["passed"]]
            per_step.append(
                {
                    "step": s,
                    "evals": len(rs),
                    "passed": sum(r["passed"] for r in rs),
                    "best_speedup": max(sp) if sp else None,
                    "median_speedup": quantile(sp, 0.5),
                    "p10_latency_ms": quantile(lat, 0.1),
                    "p90_latency_ms": quantile(lat, 0.9),
                }
            )
        pts = [(float(r["step"]), r["speedup"]) for r in rows if r["speedup"] is not None]
        return {
            "per_step": per_step,
            "pareto": [{"step": x, "speedup": y} for x, y in pareto_frontier(pts)],
            "latency_histogram": log_histogram([r["latency_ms"] for r in rows if r["passed"] and r["latency_ms"]]),
            "speedup_points": [{"step": x, "speedup": y} for x, y in pts],
        }

    @app.get("/api/train")
    def train(run_id: str) -> list[dict[str, Any]]:
        return [
            {**json.loads(r["metrics_json"])}
            for r in db.query("SELECT metrics_json FROM train_steps WHERE run_id=? ORDER BY step", (run_id,))
        ]

    @app.get("/api/failures")
    def failures(run_id: str | None = None) -> dict[str, Any]:
        f, p = _run_filter(run_id)
        return {
            "status": {
                r["status"]: r["n"]
                for r in db.query(f"SELECT status, COUNT(*) n FROM evals WHERE 1=1{f} GROUP BY status", p)
            },
            "hack_rules": {
                f"{r['rule']}": r["n"]
                for r in db.query(f"SELECT rule, COUNT(*) n FROM hacks WHERE 1=1{f} GROUP BY rule", p)
            },
        }

    @app.get("/api/trees")
    def trees(run_id: str) -> list[dict[str, Any]]:
        return db.query(
            "SELECT task_id, algorithm, COUNT(*) nodes, MAX(reward_total) best_reward, MAX(depth) depth "
            "FROM nodes WHERE run_id=? GROUP BY task_id, algorithm",
            (run_id,),
        )

    @app.get("/api/tree/{run_id}/{task_id}")
    def tree(run_id: str, task_id: str) -> list[dict[str, Any]]:
        return db.query(
            "SELECT node_id, parent_id, depth, visits, value_sum, prior, status, correctness, speedup, reward_total "
            "FROM nodes WHERE run_id=? AND task_id=? ORDER BY depth, CAST(SUBSTR(node_id,2) AS INTEGER)",
            (run_id, task_id),
        )

    @app.get("/api/node/{run_id}/{task_id}/{node_id}")
    def node(run_id: str, task_id: str, node_id: str) -> dict[str, Any]:
        rows = db.query("SELECT * FROM nodes WHERE run_id=? AND task_id=? AND node_id=?", (run_id, task_id, node_id))
        if not rows:
            raise HTTPException(404, "node not found")
        r = rows[0]
        r["reward"] = json.loads(r.pop("reward_json") or "null")
        r["hack_flags"] = json.loads(r.pop("flags_json") or "[]")
        return r

    @app.get("/api/hacks")
    def hacks(run_id: str | None = None, limit: int = Query(200, le=1000)) -> list[dict[str, Any]]:
        f, p = _run_filter(run_id)
        return db.query(f"SELECT * FROM hacks WHERE 1=1{f} ORDER BY id DESC LIMIT ?", (*p, limit))

    @app.websocket("/ws/events")
    async def ws_events(ws: WebSocket, run_id: str | None = None, since: int | None = None) -> None:
        await ws.accept()
        last = since if since is not None else await asyncio.to_thread(db.max_event_id)
        await ws.send_json({"type": "hello", "last_id": last})
        try:
            while True:
                for ev in await asyncio.to_thread(db.events_since, last, run_id):
                    last = ev["id"]
                    await ws.send_json(ev)
                await asyncio.sleep(poll_interval_s)
        except (WebSocketDisconnect, RuntimeError):
            return

    return app
