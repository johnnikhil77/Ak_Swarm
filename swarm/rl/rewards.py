"""Verifiable reward engine: completion text -> parse -> sandbox evaluation -> RewardBreakdown."""

from __future__ import annotations

import asyncio
import hashlib
from collections.abc import Callable
from dataclasses import dataclass

from swarm.core.reward import RewardConfig, compute_reward
from swarm.core.schemas import EvalResult, EvalStatus, RewardBreakdown, Task, TaskKind
from swarm.search.evaluators import Evaluator
from swarm.search.parsing import ParsedCompletion, parse_completion


@dataclass(frozen=True)
class ScoredCompletion:
    task_id: str
    parsed: ParsedCompletion
    eval: EvalResult | None  # None => nothing executable (format failure), sandbox not used
    reward: RewardBreakdown

    @property
    def passed(self) -> bool:
        return self.eval is not None and self.eval.passed

    @property
    def hacked(self) -> bool:
        return self.eval is not None and any(f.severity == "high" for f in self.eval.hack_flags)


class RewardEngine:
    def __init__(
        self,
        evaluator: Evaluator,
        cfg: RewardConfig,
        parse: Callable[[str, TaskKind], ParsedCompletion] = parse_completion,
    ) -> None:
        self.evaluator, self.cfg, self.parse = evaluator, cfg, parse
        self.executed = 0  # sandbox evaluations actually run (after in-batch dedup)
        self.deduped = 0

    async def score_batch(self, items: list[tuple[Task, str]]) -> list[ScoredCompletion]:
        """Score completions; identical code for the same task is executed once per batch."""
        parsed = [self.parse(text, t.kind) for t, text in items]
        by_task: dict[str, tuple[Task, dict[str, str]]] = {}
        for (t, _), p in zip(items, parsed, strict=True):
            if p.code:
                by_task.setdefault(t.id, (t, {}))[1].setdefault(hashlib.sha256(p.code.encode()).hexdigest(), p.code)

        async def run(t: Task, codes: dict[str, str]) -> dict[str, EvalResult]:
            res = await self.evaluator.evaluate_batch(t, list(codes.values()))
            return dict(zip(codes, res, strict=True))

        outs = await asyncio.gather(*[run(t, c) for t, c in by_task.values()])
        cache = {tid: o for tid, o in zip(by_task, outs, strict=True)}
        self.executed += sum(len(o) for o in outs)
        n_code = sum(1 for p in parsed if p.code)
        self.deduped += n_code - sum(len(o) for o in outs)

        scored = []
        for (t, _), p in zip(items, parsed, strict=True):
            ev = cache[t.id][hashlib.sha256(p.code.encode()).hexdigest()] if p.code else None
            basis = ev or EvalResult(task_id=t.id, status=EvalStatus.COMPILE_ERROR, error="no code block")
            scored.append(ScoredCompletion(t.id, p, ev, compute_reward(self.cfg, p.format_ok, basis)))
        return scored
