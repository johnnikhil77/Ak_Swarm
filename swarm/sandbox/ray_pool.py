"""Ray evaluator actors + `ray.wait`-driven scheduling with per-request failure isolation."""

from __future__ import annotations

import asyncio
import logging
import os
from typing import Any, Literal

import ray
from pydantic import BaseModel, ConfigDict, Field
from ray.exceptions import RayActorError, RayError

from swarm.core.schemas import EvalResult, EvalStatus, Task
from swarm.sandbox.isolation import DockerDriver, IsolationDriver, LocalDriver
from swarm.sandbox.runner import SandboxRunner


class DriverConfig(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    kind: Literal["local", "docker"] = "docker"
    image: str = "akswarm-sandbox"
    use_gpu: bool | None = None
    # torch/OpenMP threads per evaluation. None in EvalPool means cores // actors (see `threads_per_eval`).
    threads: int | None = Field(default=None, ge=1)


class EvalRequest(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    task: Task
    payload: str = Field(description="kernel source (KERNEL) or unified diff (SWE)")


def threads_per_eval(num_actors: int, cores: int | None = None) -> int:
    """Split the host's logical cores between concurrent evaluations, at least one thread each. Without a
    cap every evaluation starts a thread per core, and 8 actors on 12 cores ran ~80 threads and timed out."""
    return max(1, (cores if cores is not None else os.cpu_count() or 1) // num_actors)


def build_driver(cfg: DriverConfig) -> IsolationDriver:
    return LocalDriver() if cfg.kind == "local" else DockerDriver(cfg.image)


@ray.remote(max_restarts=2)
class EvaluatorActor:
    def __init__(self, cfg: DriverConfig) -> None:
        self.runner = SandboxRunner(build_driver(cfg), use_gpu=cfg.use_gpu, threads=cfg.threads)

    def evaluate(self, req: EvalRequest) -> EvalResult:
        fn = self.runner.evaluate_kernel if req.task.kind.value == "kernel" else self.runner.evaluate_swe
        return fn(req.task, req.payload)


def _infra(req: EvalRequest, msg: str) -> EvalResult:
    return EvalResult(task_id=req.task.id, status=EvalStatus.INFRA_ERROR, error=msg)


class EvalPool:
    def __init__(self, cfg: DriverConfig, num_actors: int = 2, gpus_per_actor: float = 0.0) -> None:
        if num_actors < 1:
            raise ValueError("num_actors must be >= 1")
        if not ray.is_initialized():
            ray.init(include_dashboard=False, logging_level=logging.WARNING)
            self._owns_ray = True
        else:
            self._owns_ray = False
        if cfg.threads is None:
            cfg = cfg.model_copy(update={"threads": threads_per_eval(num_actors)})
        self.cfg, self.gpus = cfg, gpus_per_actor
        self.actors = [self._spawn() for _ in range(num_actors)]

    def _spawn(self) -> Any:
        actor_cls: Any = EvaluatorActor  # ray.remote wraps the class; its stubs hide .options
        return actor_cls.options(num_gpus=self.gpus).remote(self.cfg)

    def evaluate_many(self, reqs: list[EvalRequest], batch_timeout_s: float | None = None) -> list[EvalResult]:
        """Run all requests across actors (one in flight per actor); results keep request order."""
        results: list[EvalResult | None] = [None] * len(reqs)
        pending = list(range(len(reqs)))[::-1]
        inflight: dict[ray.ObjectRef[Any], tuple[int, int]] = {}
        free = list(range(len(self.actors)))

        def dispatch() -> None:
            while pending and free:
                i, a = pending.pop(), free.pop()
                inflight[self.actors[a].evaluate.remote(reqs[i])] = (i, a)

        dispatch()
        while inflight:
            done, _ = ray.wait(list(inflight), num_returns=1, timeout=batch_timeout_s)
            if not done:
                for ref, (i, a) in list(inflight.items()):
                    ray.cancel(ref, force=True)
                    results[i] = _infra(reqs[i], "batch timeout")
                    self.actors[a] = self._spawn()
                    free.append(a)
                    del inflight[ref]
                for i in pending:
                    results[i] = _infra(reqs[i], "batch timeout before dispatch")
                break
            ref = done[0]
            i, a = inflight.pop(ref)
            try:
                results[i] = ray.get(ref)
            except RayActorError as e:
                results[i] = _infra(reqs[i], f"evaluator actor died: {e}")
                self.actors[a] = self._spawn()
            except RayError as e:
                results[i] = _infra(reqs[i], f"ray task failed: {e}")
            free.append(a)
            dispatch()
        return [r if r is not None else _infra(reqs[k], "not run") for k, r in enumerate(results)]

    async def evaluate_many_async(
        self, reqs: list[EvalRequest], batch_timeout_s: float | None = None
    ) -> list[EvalResult]:
        return await asyncio.to_thread(self.evaluate_many, reqs, batch_timeout_s)

    def shutdown(self) -> None:
        for a in self.actors:
            ray.kill(a)
        if self._owns_ray:
            ray.shutdown()
