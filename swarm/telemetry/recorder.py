"""Bridges search/training components to the run registry (listeners + final snapshots)."""

from __future__ import annotations

import json
from collections.abc import Callable
from typing import Any

from swarm.core.schemas import EvalResult, Node
from swarm.rl.rewards import ScoredCompletion
from swarm.rl.trainer import StepMetrics
from swarm.search.engine import SearchResult, SearchState, TreeNode
from swarm.telemetry.db import RunRegistry


def _eval_row(ev: EvalResult) -> dict[str, Any]:
    return {
        "status": ev.status.value,
        "passed": ev.passed,
        "correctness": ev.correctness,
        "latency_ms": ev.latency_ms,
        "baseline_ms": ev.baseline_ms,
        "speedup": ev.speedup,
        "duration_s": ev.duration_s,
    }


class Telemetry:
    def __init__(self, registry: RunRegistry) -> None:
        self.db = registry
        self._seen: set[tuple[str, int]] = set()  # (run_id, id(EvalResult)): cached results are recorded once

    # --------------------------------------------------------------- runs
    def start_run(self, kind: str, name: str, config: dict[str, Any]) -> str:
        return self.db.create_run(kind, name, config)

    def finish_run(self, run_id: str, status: str = "completed", summary: dict[str, Any] | None = None) -> None:
        self.db.finish_run(run_id, status, summary)

    # -------------------------------------------------------------- shared
    def _record_eval(
        self, run_id: str, source: str, step: int | None, task_id: str, ev: EvalResult | None, code: str
    ) -> None:
        if ev is None or (run_id, id(ev)) in self._seen:
            return
        self._seen.add((run_id, id(ev)))
        self.db.add_eval(run_id, source, step, task_id, _eval_row(ev))
        for f in ev.hack_flags:
            self.db.add_hack(run_id, source, step, task_id, f.model_dump(), code)

    @staticmethod
    def _node_row(n: Node) -> dict[str, Any]:
        a = n.attempt
        ev, rw = (a.eval, a.reward) if a else (None, None)
        return {
            "node_id": n.id,
            "parent_id": n.parent_id,
            "depth": n.depth,
            "visits": n.visits,
            "value_sum": n.value_sum,
            "prior": n.prior,
            "status": ev.status.value if ev else ("format_error" if a else "root"),
            "correctness": ev.correctness if ev else 0.0,
            "speedup": ev.speedup if ev else None,
            "reward_total": rw.total if rw else None,
            "think": a.think if a else "",
            "code": a.code if a else "",
            "error": (ev.error if ev else "") or "",
            "reward_json": rw.model_dump_json() if rw else None,
            "flags_json": json.dumps([f.model_dump() for f in ev.hack_flags]) if ev else "[]",
        }

    # ------------------------------------------------------------- search
    def search_listener(self, run_id: str, algorithm: str) -> Callable[[SearchState, list[TreeNode]], None]:
        def on_expand(st: SearchState, children: list[TreeNode]) -> None:
            tid, step = st.task.id, st.iterations + 1
            for c in children:
                self.db.upsert_node(run_id, tid, algorithm, self._node_row(c.to_schema()))
                if c.attempt:
                    self._record_eval(run_id, "search", step, tid, c.attempt.eval, c.attempt.code)
            self.db.add_point(run_id, tid, algorithm, len(st.curve) - 1, st.curve[-1].model_dump())
            self.db.add_event(
                run_id, "search_expand", {"task_id": tid, "step": step, "nodes": len(st.nodes), "evals": st.evals}
            )

        return on_expand

    def record_search_result(self, run_id: str, result: SearchResult) -> None:
        """Final snapshot: refreshes visit/value statistics after backpropagation."""
        for n in result.nodes:
            self.db.upsert_node(run_id, result.task_id, result.algorithm, self._node_row(n))
        self.db.add_event(
            run_id,
            "search_done",
            {
                "task_id": result.task_id,
                "solved": result.solved,
                "best_reward": result.best_reward,
                "stop_reason": result.stop_reason,
            },
        )

    # ------------------------------------------------------------ training
    def train_listener(self, run_id: str) -> Callable[[StepMetrics, list[ScoredCompletion]], None]:
        def on_step(m: StepMetrics, scored: list[ScoredCompletion]) -> None:
            for s in scored:
                self._record_eval(run_id, "train", m.step, s.task_id, s.eval, s.parsed.code)
            self.db.add_train_step(run_id, m.step, m.model_dump())
            self.db.add_event(
                run_id, "train_step", {"step": m.step, "reward_mean": m.reward_mean, "pass_rate": m.pass_rate}
            )

        return on_step
