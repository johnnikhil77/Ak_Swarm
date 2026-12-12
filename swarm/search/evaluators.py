"""Adapters turning sandbox runners/pools into one batch-evaluation interface."""

from __future__ import annotations

import asyncio
from typing import Protocol

from swarm.core.schemas import EvalResult, Task
from swarm.sandbox.ray_pool import EvalPool, EvalRequest
from swarm.sandbox.runner import SandboxRunner


class Evaluator(Protocol):
    async def evaluate_batch(self, task: Task, payloads: list[str]) -> list[EvalResult]: ...


class RunnerEvaluator:
    """Local parallelism via threads (each evaluation is its own subprocess)."""

    def __init__(self, runner: SandboxRunner, max_parallel: int = 4) -> None:
        self.runner, self.sem = runner, asyncio.Semaphore(max_parallel)

    async def evaluate_batch(self, task: Task, payloads: list[str]) -> list[EvalResult]:
        async def one(p: str) -> EvalResult:
            async with self.sem:
                return await self.runner.evaluate_async(task, p)

        return list(await asyncio.gather(*[one(p) for p in payloads]))


class PoolEvaluator:
    """Distributed evaluation over Ray actors (`ray.wait` scheduling inside EvalPool)."""

    def __init__(self, pool: EvalPool, batch_timeout_s: float | None = None) -> None:
        self.pool, self.timeout = pool, batch_timeout_s

    async def evaluate_batch(self, task: Task, payloads: list[str]) -> list[EvalResult]:
        return await self.pool.evaluate_many_async([EvalRequest(task=task, payload=p) for p in payloads], self.timeout)
