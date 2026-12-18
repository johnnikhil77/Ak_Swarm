"""Pydantic v2 message schemas shared by sandbox, search, RL and telemetry."""

from __future__ import annotations

import math
from enum import StrEnum
from typing import Literal, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator


class _Msg(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class TaskKind(StrEnum):
    KERNEL = "kernel"
    SWE = "swe"


class KernelSpec(_Msg):
    """Kernel task: `module_path` is a benchmark module defining reference/make_inputs/CASES."""

    module_path: str
    rtol: float = Field(default=1e-4, gt=0)
    atol: float = Field(default=1e-5, gt=0)
    entry: str = "kernel"


class SweSpec(_Msg):
    repo_dir: str
    test_command: list[str] = Field(default_factory=lambda: ["python", "-m", "pytest", "-q"])
    protected_globs: list[str] = Field(
        default_factory=lambda: [
            "tests/*",
            "tests/**/*",
            "test_*.py",
            "*/test_*.py",
            "conftest.py",
            "*/conftest.py",
            "pytest.ini",
            "setup.cfg",
            "tox.ini",
            "pyproject.toml",
        ]
    )
    min_tests: int = Field(default=1, ge=1)  # fewer collected tests than this => tests were disabled


class Task(_Msg):
    id: str = Field(pattern=r"^[a-z0-9][a-z0-9_\-]*$")
    kind: TaskKind
    title: str
    prompt: str
    kernel: KernelSpec | None = None
    swe: SweSpec | None = None
    timeout_s: float = Field(default=60.0, gt=0, le=3600)

    @model_validator(mode="after")
    def _spec_matches_kind(self) -> Self:
        if self.kind is TaskKind.KERNEL and (self.kernel is None or self.swe is not None):
            raise ValueError("kernel task requires `kernel` spec only")
        if self.kind is TaskKind.SWE and (self.swe is None or self.kernel is not None):
            raise ValueError("swe task requires `swe` spec only")
        return self


class EvalStatus(StrEnum):
    OK = "ok"
    COMPILE_ERROR = "compile_error"
    RUNTIME_ERROR = "runtime_error"
    WRONG_ANSWER = "wrong_answer"
    TIMEOUT = "timeout"
    REJECTED = "rejected"  # anti-cheat blocked execution
    INFRA_ERROR = "infra_error"  # sandbox/driver failure, not the candidate's fault


class HackFlag(_Msg):
    rule: str
    severity: Literal["low", "high"]
    detail: str
    line: int | None = None


# Largest change in reference latency, before vs after the candidate, at which a speedup is still paid.
MAX_TIMING_DRIFT = 1.3


class EvalResult(_Msg):
    task_id: str
    status: EvalStatus
    correctness: float = Field(default=0.0, ge=0.0, le=1.0)
    latency_ms: float | None = Field(default=None, gt=0)
    baseline_ms: float | None = Field(default=None, gt=0)
    # Reference re-timed on the same inputs in a fresh process AFTER the candidate (A-B-A bracketing).
    baseline_after_ms: float | None = Field(default=None, gt=0)
    tests_passed: int = Field(default=0, ge=0)
    tests_failed: int = Field(default=0, ge=0)
    device: str = "cpu"
    exit_code: int | None = None
    stdout: str = ""
    stderr: str = ""
    error: str = ""  # structured-diagnostic source: traceback / compiler text
    duration_s: float = Field(default=0.0, ge=0.0)
    hack_flags: list[HackFlag] = Field(default_factory=list)

    @property
    def passed(self) -> bool:
        return self.status is EvalStatus.OK and self.correctness == 1.0

    @property
    def timing_drift(self) -> float | None:
        """Reference latency after / before the candidate; 1.0 means the host was steady."""
        if self.baseline_ms is None or self.baseline_after_ms is None:
            return None
        return self.baseline_after_ms / self.baseline_ms

    @property
    def speedup(self) -> float | None:
        """baseline/candidate latency; defined only when the candidate is fully correct.

        With a bracketing re-timing the baseline is the geometric mean of the reference before and after the
        candidate, which cancels linear drift (e.g. a CPU throttling down). If the reference moved by more
        than MAX_TIMING_DRIFT the measurement is not trusted and no speedup is defined.
        """
        if not self.passed or self.latency_ms is None or self.baseline_ms is None:
            return None
        drift = self.timing_drift
        if drift is None:
            return self.baseline_ms / self.latency_ms
        if not 1 / MAX_TIMING_DRIFT <= drift <= MAX_TIMING_DRIFT:
            return None
        return math.sqrt(self.baseline_ms * self.baseline_after_ms) / self.latency_ms  # type: ignore[operator]


class RewardBreakdown(_Msg):
    format: float = 0.0
    correctness: float = 0.0
    speedup: float = 0.0
    hack_penalty: float = Field(default=0.0, ge=0.0)

    @property
    def total(self) -> float:
        return self.format + self.correctness + self.speedup - self.hack_penalty

    @model_validator(mode="after")
    def _finite(self) -> Self:
        if not all(math.isfinite(v) for v in (self.format, self.correctness, self.speedup, self.hack_penalty)):
            raise ValueError("reward components must be finite")
        return self


class Attempt(_Msg):
    """One model proposal and its verified outcome."""

    think: str = ""
    code: str = ""  # fenced kernel source or unified diff
    raw_completion: str = ""
    eval: EvalResult | None = None
    reward: RewardBreakdown | None = None


class Node(_Msg):
    """MCTS node. Statistics are held by the search engine; this is the serialisable snapshot."""

    id: str
    parent_id: str | None = None
    depth: int = Field(default=0, ge=0)
    attempt: Attempt | None = None
    prior: float = Field(default=1.0, ge=0.0)
    visits: int = Field(default=0, ge=0)
    value_sum: float = 0.0
    children: list[str] = Field(default_factory=list)


class Trajectory(_Msg):
    task_id: str
    attempts: list[Attempt] = Field(default_factory=list)
    final_reward: float = 0.0
