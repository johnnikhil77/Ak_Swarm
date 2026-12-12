"""GRPO training configuration (configs/grpo_train.yaml)."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

from swarm.core.reward import RewardConfig


class _Cfg(BaseModel):
    model_config = ConfigDict(extra="forbid")


class LoRASettings(_Cfg):
    enabled: bool = True
    r: int = Field(default=16, ge=1)
    alpha: int = Field(default=32, ge=1)
    dropout: float = Field(default=0.0, ge=0, le=0)   # must be 0: dropout would break old/new ratio == 1
    target_modules: list[str] | None = None            # None: PEFT's default for the architecture
    quantize_4bit: bool = False                        # QLoRA; needs CUDA + bitsandbytes (UNTESTED here)


class CurriculumSettings(_Cfg):
    pass_low: float = Field(default=0.1, ge=0, le=1)
    pass_high: float = Field(default=0.7, ge=0, le=1)
    window: int = Field(default=32, ge=4)             # recent outcomes used for the pass-rate estimate
    min_attempts: int = Field(default=8, ge=1)        # below this a task is "unknown" and prioritised
    off_band_weight: float = Field(default=0.05, ge=0)
    replay_top_k: int = Field(default=4, ge=0)

    @model_validator(mode="after")
    def _ordered(self) -> CurriculumSettings:
        if self.pass_low >= self.pass_high:
            raise ValueError("pass_low must be < pass_high")
        return self


class GRPOTrainConfig(_Cfg):
    model_name: str = "Qwen/Qwen2.5-Coder-1.5B-Instruct"
    dtype: Literal["float32", "bfloat16"] = "float32"
    device: Literal["auto", "cpu", "cuda"] = "auto"
    seed: int = 0
    steps: int = Field(default=100, ge=1)
    prompts_per_step: int = Field(default=4, ge=1)
    group_size: int = Field(default=8, ge=2)           # G completions per prompt
    max_prompt_tokens: int = Field(default=1536, ge=8)
    max_new_tokens: int = Field(default=1024, ge=1)
    temperature: float = Field(default=1.0, gt=0)      # keep 1.0: loss log-probs are taken at T=1
    clip_eps: float = Field(default=0.2, gt=0, lt=1)
    beta: float = Field(default=0.04, ge=0)            # KL coefficient vs the reference policy
    inner_epochs: int = Field(default=1, ge=1)
    lr: float = Field(default=1e-5, gt=0)
    max_grad_norm: float = Field(default=1.0, gt=0)
    adv_eps: float = Field(default=1e-4, gt=0)
    loss_agg: Literal["seq_mean", "token_mean"] = "seq_mean"
    micro_batch_size: int = Field(default=4, ge=1)     # sequences per forward/backward chunk
    checkpoint_every: int = Field(default=25, ge=1)
    lora: LoRASettings = Field(default_factory=LoRASettings)
    curriculum: CurriculumSettings = Field(default_factory=CurriculumSettings)
    reward: RewardConfig = Field(default_factory=RewardConfig)

    @classmethod
    def from_yaml(cls, path: str | Path) -> GRPOTrainConfig:
        return cls.model_validate(yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {})
