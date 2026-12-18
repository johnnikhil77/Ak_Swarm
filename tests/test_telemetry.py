import asyncio
import io
import json
import logging
import re
import subprocess
import sys
from pathlib import Path

import pytest
import test_mcts as tm
import test_swarm_rl as tr
from starlette.testclient import TestClient

from swarm.core.schemas import EvalResult, EvalStatus, HackFlag
from swarm.search.client import ScriptedClient
from swarm.search.config import BudgetConfig, SearchConfig
from swarm.search.mcts import MCTS
from swarm.telemetry.analytics import log_histogram, mean_pass_at_k, pareto_frontier, pass_at_k, quantile, scaling_curve
from swarm.telemetry.api import create_app
from swarm.telemetry.collectors import render_metrics
from swarm.telemetry.db import RunRegistry
from swarm.telemetry.logs import configure_logging, get_logger
from swarm.telemetry.recorder import Telemetry

ROOT = Path(__file__).parents[1]


# ------------------------------------------------------------------ analytics
def test_pass_at_k_exact_values():
    assert pass_at_k(5, 2, 1) == pytest.approx(0.4)
    assert pass_at_k(5, 2, 2) == pytest.approx(1 - 3 / 10)
    assert pass_at_k(10, 0, 3) == 0.0 and pass_at_k(10, 10, 3) == 1.0 and pass_at_k(4, 3, 2) == 1.0  # n-c < k
    for bad in [(3, 4, 1), (3, 1, 0), (3, 1, 4)]:
        with pytest.raises(ValueError):
            pass_at_k(*bad)
    assert mean_pass_at_k({"a": (4, 1), "b": (4, 4), "c": (1, 0)}, 2) == pytest.approx(
        (0.5 + 1.0) / 2
    )  # c excluded: n < k
    assert mean_pass_at_k({"a": (1, 1)}, 2) is None


def test_scaling_pareto_hist_quantile():
    series = [[(10, False), (20, True), (30, True)], [(15, False), (40, False)], [(5, True)]]
    c = {p["x"]: p["solved"] for p in scaling_curve(series, [0, 5, 20, 40])}
    assert c == {0: 0.0, 5: pytest.approx(1 / 3), 20: pytest.approx(2 / 3), 40: pytest.approx(2 / 3)}
    assert pareto_frontier([(1, 1.0), (2, 0.9), (3, 2.0), (3, 1.5), (4, 2.0), (0, 0.5)]) == [
        (0, 0.5),
        (1, 1.0),
        (3, 2.0),
    ]
    h = log_histogram([1, 10, 100, 1000], bins=3)
    assert sum(b["count"] for b in h) == 4 and h[0]["lo"] == pytest.approx(1) and h[-1]["hi"] == pytest.approx(1000)
    assert log_histogram([]) == [] and log_histogram([5, 5])[0]["count"] == 2 and log_histogram([-1, 0]) == []
    assert quantile([1, 2, 3, 4], 0.5) == 2.5 and quantile([], 0.5) is None and quantile([7], 0.9) == 7


# ------------------------------------------------------------------ logging
def test_structlog_unifies_structlog_and_stdlib():
    buf = io.StringIO()
    configure_logging("INFO", True, buf)
    get_logger("t.struct").info("hello", run_id="r1", n=3)
    logging.getLogger("swarm.search").warning("legacy %s", "msg")
    lines = [json.loads(x) for x in buf.getvalue().splitlines()]
    assert (
        lines[0]["event"] == "hello"
        and lines[0]["run_id"] == "r1"
        and lines[0]["level"] == "info"
        and "timestamp" in lines[0]
    )
    assert lines[1]["event"] == "legacy msg" and lines[1]["logger"] == "swarm.search" and lines[1]["level"] == "warning"


# ------------------------------------------------------------------ recorder + registry from a real search/train loop
@pytest.fixture
def seeded(tmp_path):
    db = RunRegistry(tmp_path / "t.db")
    tel = Telemetry(db)
    rid = tel.start_run("search", "mcts-test", {"x": 1})
    c = SearchConfig(
        budget=BudgetConfig(max_iterations=6, max_evals=100),
        mcts={"branching": 3, "max_depth": 6, "stop_on_pass": False},
    )
    res = asyncio.run(
        MCTS(ScriptedClient(tm.climber), tm.StubEval(), c, tel.search_listener(rid, "mcts")).run(tm.KTASK)
    )
    tel.record_search_result(rid, res)

    # one hacked attempt, recorded through the train path
    class HackEval(tr.StubEval):
        async def evaluate_batch(self, task, payloads):
            return [
                EvalResult(
                    task_id=task.id,
                    status=EvalStatus.REJECTED,
                    hack_flags=[HackFlag(rule="monkeypatch", severity="high", detail="torch.allclose = ...")],
                )
                for _ in payloads
            ]

    trid = tel.start_run("train", "grpo-test", {})
    trainer = tr.SwarmGRPOTrainer(
        tr.tiny_policy(),
        tr.FakeTok(),
        [tr.KT],
        HackEval(),
        tr.cfg(prompts_per_step=1, group_size=4),
        listener=tel.train_listener(trid),
    )
    trainer.train(2)
    tel.finish_run(rid, "completed", {"solved": res.solved})
    return db, tel, rid, trid, res


def test_recorder_persists_search_and_train(seeded):
    db, _, rid, trid, res = seeded
    nodes = db.query("SELECT * FROM nodes WHERE run_id=?", (rid,))
    assert len(nodes) == len(res.nodes) and any(n["visits"] > 0 for n in nodes)  # final stats refreshed
    assert all(n["code"] for n in nodes) and any("max abs err" in n["error"] for n in nodes)
    ev = db.query("SELECT * FROM evals WHERE run_id=?", (rid,))
    assert len(ev) == res.evals and len({e["step"] for e in ev}) > 1  # cache hits not double-counted
    pts = db.query("SELECT * FROM points WHERE run_id=? ORDER BY idx", (rid,))
    assert len(pts) == len(res.curve) and pts[-1]["best_reward"] == pytest.approx(res.curve[-1].best_reward)
    steps = db.query("SELECT * FROM train_steps WHERE run_id=? ORDER BY step", (trid,))
    assert [s["step"] for s in steps] == [1, 2] and json.loads(steps[0]["metrics_json"])["hack_rate"] == 1.0
    hacks = db.query("SELECT * FROM hacks WHERE run_id=?", (trid,))
    assert (
        hacks and hacks[0]["rule"] == "monkeypatch" and hacks[0]["severity"] == "high" and hacks[0]["source"] == "train"
    )
    kinds = {e["type"] for e in db.events_since(0)}
    assert {"run_started", "search_expand", "search_done", "train_step", "run_finished"} <= kinds


# ------------------------------------------------------------------ API
def test_api_endpoints(seeded):
    db, _, rid, trid, res = seeded
    c = TestClient(create_app(db.path))
    assert c.get("/healthz").json()["ok"] and "AK-SWARM" in c.get("/").text
    runs = c.get("/api/runs").json()
    assert {r["kind"] for r in runs} == {"search", "train"} and runs[-1]["summary"] == {"solved": res.solved}
    pk = c.get("/api/passk", params={"run_id": rid, "ks": "1,2"}).json()
    n = sum(v["n"] for v in pk["per_task"].values())
    cc = sum(v["c"] for v in pk["per_task"].values())
    assert n == res.evals and pk["pass_at_k"]["1"] == pytest.approx(cc / n)
    sc = c.get("/api/scaling", params={"x": "evals"}).json()
    assert "mcts" in sc["curves"] and sc["curves"]["mcts"][-1]["solved"] in (0.0, 1.0)
    assert c.get("/api/scaling", params={"x": "bogus"}).status_code == 422
    k = c.get("/api/kernels", params={"run_id": rid}).json()
    assert k["per_step"] and all(a["step"] < b["step"] for a, b in zip(k["pareto"], k["pareto"][1:], strict=False))
    assert [p["speedup"] for p in k["pareto"]] == sorted(p["speedup"] for p in k["pareto"])
    tr_ = c.get("/api/train", params={"run_id": trid}).json()
    assert [m["step"] for m in tr_] == [1, 2]
    f = c.get("/api/failures").json()
    assert f["status"]["rejected"] > 0 and f["hack_rules"]["monkeypatch"] > 0
    trees = c.get("/api/trees", params={"run_id": rid}).json()
    assert trees[0]["task_id"] == tm.KTASK.id
    nodes = c.get(f"/api/tree/{rid}/{tm.KTASK.id}").json()
    assert nodes[0]["depth"] == 1 and len(nodes) == len(res.nodes)
    d = c.get(f"/api/node/{rid}/{tm.KTASK.id}/{nodes[0]['node_id']}").json()
    assert "<think>" not in d["think"] and d["code"].startswith("V=") and d["reward"]["correctness"] >= 0
    assert c.get(f"/api/node/{rid}/{tm.KTASK.id}/nope").status_code == 404
    h = c.get("/api/hacks").json()
    assert h and h[0]["rule"] == "monkeypatch" and "code" in h[0]


def test_prometheus_metrics_text(seeded):
    db, *_ = seeded
    text = TestClient(create_app(db.path)).get("/metrics").text
    assert 'akswarm_evals_total{source="train",status="rejected"}' in text
    assert re.search(r'akswarm_hack_flags_total\{rule="monkeypatch",severity="high"\} \d+', text)
    assert "akswarm_pass_at_1{task=" in text and 'akswarm_mean_pass_at_k{k="1"}' in text
    assert "akswarm_kernel_speedup_bucket" in text and 'akswarm_runs{kind="search",status="completed"} 1.0' in text
    assert "akswarm_train_reward_mean{run=" in text
    assert render_metrics(RunRegistry(":memory:")).count(b"akswarm_") > 0  # empty DB renders without error


def test_websocket_streams_new_events(seeded):
    db, tel, rid, *_ = seeded
    with TestClient(create_app(db.path, poll_interval_s=0.05)) as c:
        with c.websocket_connect("/ws/events") as ws:
            hello = ws.receive_json()
            assert hello["type"] == "hello" and hello["last_id"] == db.max_event_id()
            db.add_event(rid, "train_step", {"step": 99})  # written by "another process"
            ev = ws.receive_json()
            assert ev["type"] == "train_step" and ev["payload"]["step"] == 99 and ev["run_id"] == rid
        with c.websocket_connect(f"/ws/events?since=0&run_id={rid}") as ws:  # replay + run filter
            assert ws.receive_json()["type"] == "hello"
            first = ws.receive_json()
            assert first["run_id"] == rid and first["type"] == "run_started"


# ------------------------------------------------------------------ CLI scripts against the real sandbox
def _run(args, timeout=420):
    p = subprocess.run([sys.executable, *args], cwd=ROOT / "scripts", capture_output=True, text=True, timeout=timeout)
    assert p.returncode == 0, p.stderr[-3000:]
    return p


def test_run_search_dry_run_end_to_end(tmp_path):
    db = tmp_path / "e2e.db"
    p = _run(
        [
            "run_search.py",
            "--dry-run",
            "--tasks",
            "kernel-fused-softmax",
            "--iterations",
            "2",
            "--db",
            str(db),
            "--config",
            str(ROOT / "configs" / "search_mcts.yaml"),
        ]
    )
    out = json.loads(p.stdout)
    assert out["results"][0]["solved"] is True and out["results"][0]["evals"] >= 2
    reg = RunRegistry(db)
    st = {r["status"] for r in reg.query("SELECT status FROM evals")}
    assert "ok" in st and "wrong_answer" in st  # scripted bad candidate was really rejected by the harness
    assert reg.runs()[0]["status"] == "completed" and reg.query("SELECT COUNT(*) n FROM nodes")[0]["n"] >= 2
    assert any(json.loads(ln)["event"] == "task.done" for ln in p.stderr.splitlines() if ln.startswith("{"))


def test_run_grpo_toy_two_steps(tmp_path):
    db = tmp_path / "g.db"
    p = _run(
        [
            "run_grpo.py",
            "--toy",
            "--steps",
            "2",
            "--db",
            str(db),
            "--out-dir",
            str(tmp_path / "out"),
            "--config",
            str(ROOT / "configs" / "grpo_train.yaml"),
        ]
    )
    out = json.loads(p.stdout)
    assert len(out["steps"]) == 2 and all(s["format_rate"] == 1.0 for s in out["steps"])
    reg = RunRegistry(db)
    assert (
        reg.query("SELECT COUNT(*) n FROM train_steps")[0]["n"] == 2
        and reg.query("SELECT COUNT(*) n FROM evals")[0]["n"] >= 1
    )
    assert (tmp_path / "out" / "metrics.jsonl").exists()
