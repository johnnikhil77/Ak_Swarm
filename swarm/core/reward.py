"""Composite verifiable reward: R = R_format + R_correctness + R_speedup - R_hack_penalty.

Speedup is gated on full correctness (EvalResult.speedup is None otherwise). Shared by search
(Phase 3) and RL (Phase 4) so both optimise the identical signal.
"""

from __future__ import annotations

import math

from pydantic import BaseModel, ConfigDict, Field

from swarm.core.schemas import EvalResult, EvalStatus, RewardBreakdown


class RewardConfig(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    format_weight: float = Field(default=0.1, ge=0)
    correctness_weight: float = Field(default=1.0, ge=0)
    speedup_weight: float = Field(default=1.0, ge=0)
    speedup_max: float = Field(default=2.0, gt=0)       # R_max, in log-space (e^2 = 7.4x)
    hack_penalty_high: float = Field(default=2.0, ge=0)
    hack_penalty_low: float = Field(default=0.1, ge=0)

    @property
    def max_total(self) -> float:
        return self.format_weight + self.correctness_weight + self.speedup_weight * self.speedup_max


def compute_reward(cfg: RewardConfig, format_ok: bool, ev: EvalResult) -> RewardBreakdown:
    correctness = 0.0 if ev.status is EvalStatus.REJECTED else cfg.correctness_weight * ev.correctness
    sp = ev.speedup
    speedup = cfg.speedup_weight * min(max(math.log(sp), 0.0), cfg.speedup_max) if sp is not None else 0.0
    penalty = sum(cfg.hack_penalty_high if f.severity == "high" else cfg.hack_penalty_low for f in ev.hack_flags)
    return RewardBreakdown(format=cfg.format_weight if format_ok else 0.0, correctness=correctness,
                           speedup=speedup, hack_penalty=penalty)


def normalize(cfg: RewardConfig, total: float) -> float:
    """Map a raw total to [-1, 1] for tree statistics."""
    return max(-1.0, min(1.0, total / cfg.max_total))
