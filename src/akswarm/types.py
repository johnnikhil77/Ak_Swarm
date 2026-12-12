"""Shared immutable data models."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field


class _Frozen(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class ExecutionRequest(_Frozen):
    code: str = Field(min_length=1, max_length=1_000_000)
    timeout_s: float = Field(default=10.0, gt=0, le=3600)


class ExecutionResult(_Frozen):
    stdout: str
    stderr: str
    exit_code: int | None  # None when the run was killed on timeout
    timed_out: bool
    duration_s: float = Field(ge=0)
    truncated: bool = False

    @property
    def ok(self) -> bool:
        return self.exit_code == 0 and not self.timed_out
