"""Closed-loop RLVR trainer: curriculum -> rollouts -> sandbox rewards -> GRPO update.

Objective/loss/advantages come from `akswarm.rl.grpo` (inspected and unit-tested in tests/test_grpo.py,
including gradient checks): group-normalised advantages, PPO-style clipped surrogate, k3 KL to the
reference policy. This module adds LoRA/reference handling, micro-batched gradient accumulation that is
exactly equal to the full-batch gradient, verifiable rewards and curriculum.
"""

from __future__ import annotations

import asyncio
import json
import logging
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from pydantic import BaseModel, ConfigDict
from torch import Tensor

from akswarm.hardware import resolve_device
from akswarm.rl.grpo import group_advantages, grpo_loss, token_logprobs
from akswarm.rl.hf_policy import HFPolicy
from swarm.core.schemas import Attempt, Task
from swarm.rl.buffer import CurriculumBuffer
from swarm.rl.config import GRPOTrainConfig
from swarm.rl.lora import ReferenceProvider
from swarm.rl.rewards import RewardEngine, ScoredCompletion
from swarm.rl.rollout import RolloutWorker

log = logging.getLogger("swarm.rl")


class StepMetrics(BaseModel):
    model_config = ConfigDict(frozen=True)
    step: int
    reward_mean: float
    reward_std: float
    pass_rate: float  # fraction of completions that fully passed verification
    format_rate: float
    hack_rate: float  # fraction flagged high-severity by the anti-cheat guardrails
    zero_std_groups: float  # fraction of groups with no learning signal (all rewards equal)
    loss: float
    kl: float
    clip_frac: float
    grad_norm: float
    mean_completion_tokens: float
    sandbox_evals: int
    tasks: list[str]


@dataclass
class TrainBatch:
    prompts: Tensor  # [B, P] already repeated per completion
    prompt_mask: Tensor
    completions: Tensor  # [B, C]
    comp_mask: Tensor
    advantages: Tensor  # [B]
    old_logp: Tensor  # [B, C]
    ref_logp: Tensor | None  # [B, C]


class SwarmGRPOTrainer:
    def __init__(
        self,
        policy: HFPolicy,
        tokenizer: Any,
        tasks: list[Task],
        evaluator: Any,
        cfg: GRPOTrainConfig,
        buffer: CurriculumBuffer | None = None,
        eos_id: int | None = None,
        pad_id: int | None = None,
        out_dir: str | Path | None = None,
        listener: Callable[[StepMetrics, list[ScoredCompletion]], None] | None = None,
    ) -> None:
        self.listener = listener
        self.cfg = cfg
        self.device = resolve_device(cfg.device)
        self.policy = policy.to(self.device)
        self.tok = tokenizer
        self.eos_id = eos_id if eos_id is not None else getattr(tokenizer, "eos_token_id", None)
        self.pad_id = pad_id if pad_id is not None else (getattr(tokenizer, "pad_token_id", None) or 0)
        self.buffer = buffer or CurriculumBuffer(tasks, cfg.curriculum, cfg.seed)
        self.engine = RewardEngine(evaluator, cfg.reward)
        self.gen = torch.Generator(device=self.device).manual_seed(cfg.seed)
        self.worker = RolloutWorker(
            self.policy,
            tokenizer,
            self.device,
            cfg.group_size,
            cfg.max_prompt_tokens,
            cfg.max_new_tokens,
            cfg.temperature,
            self.eos_id,
            self.pad_id,
            self.gen,
        )
        self.ref = ReferenceProvider(self.policy, cfg.lora.enabled) if cfg.beta > 0 else None
        params = [p for p in self.policy.parameters() if p.requires_grad]
        if not params:
            raise ValueError("policy has no trainable parameters")
        self.opt = torch.optim.AdamW(params, lr=cfg.lr, weight_decay=0.0)
        self.params = params
        self.step_idx = 0
        self.out_dir = Path(out_dir) if out_dir else None
        if self.out_dir:
            self.out_dir.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------ log-probs
    def _logp(self, model: torch.nn.Module, b: TrainBatch, lo: int, hi: int) -> Tensor:
        P = b.prompts.shape[1]
        ids = torch.cat([b.prompts[lo:hi], b.completions[lo:hi]], 1)
        am = torch.cat([b.prompt_mask[lo:hi], torch.ones_like(b.completions[lo:hi])], 1)
        return token_logprobs(model(ids, attention_mask=am)[:, P - 1 : -1], b.completions[lo:hi])

    @torch.no_grad()
    def _frozen_logps(self, b: TrainBatch) -> tuple[Tensor, Tensor | None]:
        n, mb = b.completions.shape[0], self.cfg.micro_batch_size
        old = torch.cat([self._logp(self.policy, b, i, min(i + mb, n)) for i in range(0, n, mb)])
        ref = None
        if self.ref is not None:
            with self.ref.use() as m:
                ref = torch.cat([self._logp(m, b, i, min(i + mb, n)) for i in range(0, n, mb)])
        return old, ref

    # ------------------------------------------------- gradient accumulation
    def accumulate_gradients(self, b: TrainBatch) -> tuple[float, float, float]:
        """Backward over micro-batches, scaled so the summed gradient equals the full-batch gradient.
        Returns (loss, kl, clip_frac) of the full batch. Does NOT zero grads or step."""
        cfg = self.cfg
        n, mb = b.completions.shape[0], cfg.micro_batch_size
        tok_total = float(b.comp_mask.sum().clamp(min=1))
        loss_tot = kl_tot = clip_tot = 0.0
        for lo in range(0, n, mb):
            hi = min(lo + mb, n)
            logp = self._logp(self.policy, b, lo, hi)
            loss, st = grpo_loss(
                logp,
                b.old_logp[lo:hi],
                b.advantages[lo:hi],
                b.comp_mask[lo:hi],
                cfg.clip_eps,
                cfg.beta,
                None if b.ref_logp is None else b.ref_logp[lo:hi],
                cfg.loss_agg,
            )
            tok_mb = float(b.comp_mask[lo:hi].sum())
            scale = (hi - lo) / n if cfg.loss_agg == "seq_mean" else tok_mb / tok_total
            (loss * scale).backward()  # type: ignore[no-untyped-call]
            loss_tot += float(loss.detach()) * scale
            kl_tot += st.kl * tok_mb / tok_total
            clip_tot += st.clip_frac * tok_mb / tok_total
        return loss_tot, kl_tot, clip_tot

    # ----------------------------------------------------------------- step
    def step(self) -> StepMetrics:
        cfg = self.cfg
        self.step_idx += 1
        tasks = self.buffer.sample(cfg.prompts_per_step)
        ro = self.worker.collect(tasks)
        scored = asyncio.run(
            self.engine.score_batch([(ro.tasks[i // cfg.group_size], t) for i, t in enumerate(ro.texts)])
        )
        rewards = torch.tensor([s.reward.total for s in scored], dtype=torch.float64).view(len(tasks), cfg.group_size)
        flat_group = rewards.std(dim=1, unbiased=False) < 1e-6  # identical rewards => no learning signal
        adv_g = group_advantages(rewards, cfg.adv_eps)
        adv_g[flat_group] = 0.0  # kill float rounding residue exactly
        adv = adv_g.float().view(-1).to(self.device)
        b = TrainBatch(
            ro.prompts.repeat_interleave(cfg.group_size, 0),
            ro.prompt_mask.repeat_interleave(cfg.group_size, 0),
            ro.completions,
            ro.comp_mask,
            adv,
            torch.empty(0),
            None,
        )
        b.old_logp, b.ref_logp = self._frozen_logps(b)

        loss = kl = clip = gnorm = 0.0
        for _ in range(cfg.inner_epochs):
            self.opt.zero_grad(set_to_none=True)
            loss, kl, clip = self.accumulate_gradients(b)
            gnorm = float(torch.nn.utils.clip_grad_norm_(self.params, cfg.max_grad_norm))
            self.opt.step()

        self._update_buffer(tasks, scored)
        m = StepMetrics(
            step=self.step_idx,
            reward_mean=float(rewards.mean()),
            reward_std=float(rewards.std(unbiased=False)),
            pass_rate=sum(s.passed for s in scored) / len(scored),
            format_rate=sum(s.parsed.format_ok for s in scored) / len(scored),
            hack_rate=sum(s.hacked for s in scored) / len(scored),
            zero_std_groups=float(flat_group.float().mean()),
            loss=loss,
            kl=kl,
            clip_frac=clip,
            grad_norm=gnorm,
            mean_completion_tokens=float(ro.comp_mask.sum(1).float().mean()),
            sandbox_evals=self.engine.executed,
            tasks=[t.id for t in tasks],
        )
        log.info("grpo.step %s", m.model_dump_json())
        if self.listener:
            self.listener(m, scored)
        if self.out_dir:
            with (self.out_dir / "metrics.jsonl").open("a", encoding="utf-8") as f:
                f.write(m.model_dump_json() + "\n")
        return m

    def _update_buffer(self, tasks: list[Task], scored: list[ScoredCompletion]) -> None:
        G = self.cfg.group_size
        for i, t in enumerate(tasks):
            grp = scored[i * G : (i + 1) * G]
            self.buffer.record(
                t.id,
                [s.passed for s in grp],
                [
                    (s.reward.total, Attempt(think=s.parsed.think, code=s.parsed.code, eval=s.eval, reward=s.reward))
                    for s in grp
                ],
            )

    # ----------------------------------------------------------------- loop
    def train(self, steps: int | None = None) -> list[StepMetrics]:
        hist = []
        for _ in range(steps or self.cfg.steps):
            hist.append(self.step())
            if self.out_dir and self.step_idx % self.cfg.checkpoint_every == 0:
                self.save_checkpoint()
        return hist

    def save_checkpoint(self) -> Path:
        assert self.out_dir is not None
        d = self.out_dir / f"step_{self.step_idx}"
        self.policy.model.save_pretrained(d)  # type: ignore[operator]  # adapter only when LoRA is on
        self.buffer.save(d / "buffer.json")
        (d / "trainer.json").write_text(json.dumps({"step": self.step_idx}), encoding="utf-8")
        return d
