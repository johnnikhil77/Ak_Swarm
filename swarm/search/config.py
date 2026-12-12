"""Search configuration (loaded from configs/search_mcts.yaml)."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field

from swarm.core.reward import RewardConfig


class _Cfg(BaseModel):
    model_config = ConfigDict(extra="forbid")


class LLMConfig(_Cfg):
    backend: Literal["vllm", "ollama"] = "vllm"
    base_url: str = "http://localhost:8000"
    model: str = "deepseek-ai/DeepSeek-R1-Distill-Qwen-7B"
    api_key: str | None = None
    temperature: float = Field(default=0.8, ge=0, le=2)
    max_tokens: int = Field(default=2048, ge=16)
    timeout_s: float = Field(default=120.0, gt=0)
    max_retries: int = Field(default=3, ge=0)
    backoff_s: float = Field(default=0.5, ge=0)
    max_concurrency: int = Field(default=8, ge=1)
    request_logprobs: bool = True  # vLLM only; used for PUCT priors


class MCTSConfig(_Cfg):
    c_puct: float = Field(default=1.4, ge=0)
    branching: int = Field(default=3, ge=1)
    max_depth: int = Field(default=4, ge=1)
    history_limit: int = Field(default=3, ge=0)   # ancestor attempts shown to the model
    prior_temperature: float = Field(default=1.0, gt=0)
    stop_on_pass: bool | None = None              # None: stop for SWE tasks, keep optimising kernels


class BudgetConfig(_Cfg):
    max_iterations: int = Field(default=20, ge=1)  # MCTS expansions / BoN rounds
    max_evals: int | None = Field(default=100, ge=1)
    max_tokens: int | None = Field(default=None, ge=1)
    max_seconds: float | None = Field(default=None, gt=0)


class BestOfNConfig(_Cfg):
    n: int = Field(default=8, ge=1)
    rounds: int = Field(default=1, ge=1)           # 1 = plain Best-of-N; >1 = iterative refinement


class SearchConfig(_Cfg):
    llm: LLMConfig = Field(default_factory=LLMConfig)
    mcts: MCTSConfig = Field(default_factory=MCTSConfig)
    best_of_n: BestOfNConfig = Field(default_factory=BestOfNConfig)
    budget: BudgetConfig = Field(default_factory=BudgetConfig)
    reward: RewardConfig = Field(default_factory=RewardConfig)

    @classmethod
    def from_yaml(cls, path: str | Path) -> SearchConfig:
        return cls.model_validate(yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {})
