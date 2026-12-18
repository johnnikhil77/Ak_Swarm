"""Group Relative Policy Optimisation (DeepSeekMath, Shao et al. 2024) in PyTorch.

Objective per sampled completion o_i in a group of G completions for the same prompt:
    A_i   = (r_i - mean(r)) / (std(r) + eps)                      (group-relative advantage)
    rho_t = pi_theta(o_t | .) / pi_old(o_t | .)
    J     = E[ min(rho_t A_i, clip(rho_t, 1-e, 1+e) A_i) - beta * KL_t ]
    KL_t  = pi_ref/pi_theta - log(pi_ref/pi_theta) - 1            (k3 estimator, >= 0)
The loss is -J. std is the population std (ddof=0). No value network is used.
"""

from __future__ import annotations

import copy
from collections.abc import Callable
from dataclasses import dataclass
from typing import cast

import torch
from torch import Tensor, nn

from akswarm.config import GRPOConfig
from akswarm.hardware import resolve_device
from akswarm.observability import get_logger, log_event, metrics

_log = get_logger("grpo")

RewardFn = Callable[[Tensor, list[int]], float]  # (prompt_ids[P], completion_ids) -> reward


def group_advantages(rewards: Tensor, eps: float = 1e-4) -> Tensor:
    """rewards [num_prompts, group_size] -> advantages of the same shape."""
    if rewards.ndim != 2 or rewards.shape[1] < 2:
        raise ValueError("rewards must have shape [num_prompts, group_size>=2]")
    mean = rewards.mean(dim=1, keepdim=True)
    std = rewards.std(dim=1, keepdim=True, unbiased=False)
    return (rewards - mean) / (std + eps)


def token_logprobs(logits: Tensor, tokens: Tensor) -> Tensor:
    """logits [B,T,V], tokens [B,T] -> log pi(token) [B,T], computed in float32."""
    logp = torch.log_softmax(logits.float(), dim=-1)
    return logp.gather(-1, tokens.unsqueeze(-1)).squeeze(-1)


def kl_k3(logp: Tensor, ref_logp: Tensor) -> Tensor:
    """Schulman's k3 estimator of KL(pi_theta || pi_ref) from samples of pi_theta."""
    d = ref_logp - logp
    return torch.exp(d) - d - 1.0


@dataclass(frozen=True)
class LossStats:
    kl: float
    clip_frac: float


def grpo_loss(
    logp: Tensor,
    old_logp: Tensor,
    advantages: Tensor,
    mask: Tensor,
    clip_eps: float = 0.2,
    beta: float = 0.0,
    ref_logp: Tensor | None = None,
    loss_agg: str = "seq_mean",
) -> tuple[Tensor, LossStats]:
    """logp/old_logp/ref_logp/mask: [B,T]; advantages: [B]. old_logp and ref_logp are constants."""
    if beta > 0 and ref_logp is None:
        raise ValueError("ref_logp is required when beta > 0")
    m = mask.to(logp.dtype)
    ratio = torch.exp(logp - old_logp.detach())
    adv = advantages.detach().unsqueeze(-1)
    surrogate = torch.minimum(ratio * adv, ratio.clamp(1 - clip_eps, 1 + clip_eps) * adv)
    per_token = -surrogate
    kl = torch.zeros_like(logp)
    if ref_logp is not None:
        kl = kl_k3(logp, ref_logp.detach())
        if beta > 0:
            per_token = per_token + beta * kl
    if loss_agg == "seq_mean":
        loss = ((per_token * m).sum(1) / m.sum(1).clamp(min=1)).mean()
    elif loss_agg == "token_mean":
        loss = (per_token * m).sum() / m.sum().clamp(min=1)
    else:
        raise ValueError(f"unknown loss_agg {loss_agg!r}")
    n = m.sum().clamp(min=1)
    clipped = ((ratio - 1).abs() > clip_eps) & (
        ((adv > 0) & (ratio > 1 + clip_eps)) | ((adv < 0) & (ratio < 1 - clip_eps))
    )
    stats = LossStats(
        kl=float((kl.detach() * m).sum() / n),
        clip_frac=float((clipped.to(m.dtype) * m).sum() / n),
    )
    return loss, stats


class GRPOTrainer:
    """Trains `policy` (maps ids [B,T] -> logits [B,T,V]; should be dropout-free so that the
    old/new ratio is exactly 1 at the first inner epoch)."""

    def __init__(
        self,
        policy: nn.Module,
        reward_fn: RewardFn,
        config: GRPOConfig | None = None,
        eos_id: int | None = None,
        pad_id: int = 0,
    ) -> None:
        self.cfg = config or GRPOConfig()
        self.device = resolve_device(self.cfg.device)
        self.policy = policy.to(self.device)
        self.ref: nn.Module | None = None
        if self.cfg.beta > 0:
            self.ref = copy.deepcopy(self.policy).eval()
            for p in self.ref.parameters():
                p.requires_grad_(False)
        self.reward_fn = reward_fn
        self.eos_id, self.pad_id = eos_id, pad_id
        self.opt = torch.optim.Adam(self.policy.parameters(), lr=self.cfg.lr)
        self.gen = torch.Generator(device=self.device).manual_seed(self.cfg.seed)

    @torch.no_grad()
    def sample(self, prompts: Tensor, prompt_mask: Tensor | None = None) -> tuple[Tensor, Tensor]:
        """prompts [N,P] (left-padded if prompt_mask [N,P] given) -> each repeated G times;
        returns completions [N*G,C], mask [N*G,C].

        Uses `policy.generate_tokens` (KV-cached) when the policy provides it, else a plain
        re-forward loop. Sampling uses cfg.temperature but log-probs for the loss are taken at
        temperature 1 (same for old/new, so the ratio is consistent)."""
        cfg = self.cfg
        seq = prompts.to(self.device).repeat_interleave(cfg.group_size, dim=0)
        pm = None if prompt_mask is None else prompt_mask.to(self.device).repeat_interleave(cfg.group_size, dim=0)
        gen_fn = getattr(self.policy, "generate_tokens", None)
        if gen_fn is not None:
            return cast(
                tuple[Tensor, Tensor],
                gen_fn(seq, pm, cfg.max_new_tokens, cfg.temperature, self.eos_id, self.pad_id, self.gen),
            )
        if pm is not None:
            raise ValueError("prompt_mask requires a policy with generate_tokens (e.g. HFPolicy)")
        B = seq.shape[0]
        done = torch.zeros(B, dtype=torch.bool, device=self.device)
        toks, masks = [], []
        for _ in range(cfg.max_new_tokens):
            logits = self.policy(seq)[:, -1].float() / cfg.temperature
            nxt = torch.multinomial(torch.softmax(logits, -1), 1, generator=self.gen).squeeze(-1)
            nxt = torch.where(done, torch.full_like(nxt, self.pad_id), nxt)
            masks.append(~done)
            toks.append(nxt)
            if self.eos_id is not None:
                done = done | (nxt == self.eos_id)
            seq = torch.cat([seq, nxt.unsqueeze(-1)], dim=1)
        return torch.stack(toks, 1), torch.stack(masks, 1)

    def _logp(self, model: nn.Module, prompts_rep: Tensor, comp: Tensor, pm: Tensor | None = None) -> Tensor:
        P = prompts_rep.shape[1]
        ids = torch.cat([prompts_rep, comp], dim=1)
        if pm is None:
            logits = model(ids)
        else:
            logits = model(ids, attention_mask=torch.cat([pm, torch.ones_like(comp)], dim=1))
        return token_logprobs(logits[:, P - 1 : -1], comp)

    def step(self, prompts: Tensor, prompt_mask: Tensor | None = None) -> dict[str, float]:
        cfg = self.cfg
        comp, mask = self.sample(prompts, prompt_mask)
        rep = prompts.to(self.device).repeat_interleave(cfg.group_size, dim=0)
        pm = None if prompt_mask is None else prompt_mask.to(self.device).repeat_interleave(cfg.group_size, dim=0)
        rewards = torch.empty(comp.shape[0])
        for i in range(comp.shape[0]):
            ids = comp[i][mask[i]].tolist()
            pr = rep[i] if pm is None else rep[i][pm[i].bool()]
            rewards[i] = float(self.reward_fn(pr.cpu(), ids))
        rewards = rewards.view(-1, cfg.group_size)
        adv = group_advantages(rewards, cfg.adv_eps).view(-1).to(self.device)
        with torch.no_grad():
            old_logp = self._logp(self.policy, rep, comp, pm)
            ref_logp = self._logp(self.ref, rep, comp, pm) if self.ref is not None else None
        loss_v = 0.0
        stats = LossStats(0.0, 0.0)
        for _ in range(cfg.inner_epochs):
            logp = self._logp(self.policy, rep, comp, pm)
            loss, stats = grpo_loss(logp, old_logp, adv, mask, cfg.clip_eps, cfg.beta,
                                    ref_logp, cfg.loss_agg)  # fmt: skip
            self.opt.zero_grad(set_to_none=True)
            loss.backward()  # type: ignore[no-untyped-call]
            nn.utils.clip_grad_norm_(self.policy.parameters(), cfg.max_grad_norm)
            self.opt.step()
            loss_v = float(loss.detach())
        out = {"reward_mean": float(rewards.mean()), "loss": loss_v,
               "kl": stats.kl, "clip_frac": stats.clip_frac}  # fmt: skip
        metrics.observe("grpo.reward_mean", out["reward_mean"])
        log_event(
            _log,
            "grpo.step",
            reward_mean=out["reward_mean"],
            loss=out["loss"],
            kl=out["kl"],
            clip_frac=out["clip_frac"],
        )
        return out
