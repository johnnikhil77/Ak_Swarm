"""Typed configuration."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class _Cfg(BaseModel):
    model_config = ConfigDict(extra="forbid")


class SandboxConfig(_Cfg):
    image: str = Field(default="python:3.11-slim", pattern=r"^[a-zA-Z0-9][a-zA-Z0-9_.:/@\-]*$")
    memory_mb: int = Field(default=256, ge=16, le=65536)
    cpus: float = Field(default=1.0, gt=0, le=64)
    pids_limit: int = Field(default=64, ge=8, le=4096)
    max_output_bytes: int = Field(default=65536, ge=1024)
    network: bool = False
    docker_bin: list[str] = Field(default_factory=lambda: ["docker"], min_length=1)


class RayConfig(_Cfg):
    address: str | None = None
    num_cpus: int | None = Field(default=None, ge=1)


class SearchConfig(_Cfg):
    best_of_n: int = Field(default=8, ge=1)
    mcts_iterations: int = Field(default=200, ge=1)
    exploration: float = Field(default=1.4142135623730951, ge=0)
    seed: int = 0


class GRPOConfig(_Cfg):
    group_size: int = Field(default=8, ge=2)
    max_new_tokens: int = Field(default=16, ge=1)
    temperature: float = Field(default=1.0, gt=0)
    clip_eps: float = Field(default=0.2, gt=0, lt=1)
    beta: float = Field(default=0.0, ge=0)  # KL coefficient; 0 disables the reference model
    inner_epochs: int = Field(default=1, ge=1)
    lr: float = Field(default=1e-3, gt=0)
    max_grad_norm: float = Field(default=1.0, gt=0)
    adv_eps: float = Field(default=1e-4, gt=0)
    loss_agg: Literal["seq_mean", "token_mean"] = "seq_mean"
    device: Literal["auto", "cpu", "cuda"] = "auto"
    seed: int = 0


class SwarmConfig(_Cfg):
    sandbox: SandboxConfig = Field(default_factory=SandboxConfig)
    ray: RayConfig = Field(default_factory=RayConfig)
    search: SearchConfig = Field(default_factory=SearchConfig)
    grpo: GRPOConfig = Field(default_factory=GRPOConfig)
    log_level: str = "INFO"

    @classmethod
    def from_file(cls, path: str | Path) -> SwarmConfig:
        return cls.model_validate(json.loads(Path(path).read_text(encoding="utf-8")))
