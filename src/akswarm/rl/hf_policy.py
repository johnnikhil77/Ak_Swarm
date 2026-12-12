"""Hugging Face causal-LM adapter for GRPOTrainer.

Provides left-padding-aware forward passes (attention mask + position ids) and KV-cached
sampling. Works with any `transformers` causal LM that accepts `position_ids` and returns
`past_key_values` (GPT-2, Llama, Qwen, ...). Weights are loaded by the caller / `from_pretrained`
(which downloads from the Hub - nothing here downloads on its own).
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, cast

import torch
from torch import Tensor, nn

from akswarm.sandbox.docker import DockerSandbox
from akswarm.swarm import make_code_scorer


def disable_dropout(model: nn.Module) -> int:
    """Set every Dropout to p=0 so old/new log-probs agree exactly (ratio==1 on-policy)."""
    n = 0
    for m in model.modules():
        if isinstance(m, nn.Dropout) and m.p != 0:
            m.p = 0.0
            n += 1
    return n


class HFPolicy(nn.Module):
    def __init__(self, model: nn.Module, turn_off_dropout: bool = True, grad_checkpointing: bool = False):
        super().__init__()
        self.model = model
        if turn_off_dropout:
            disable_dropout(model)
        if grad_checkpointing:
            model.gradient_checkpointing_enable()  # type: ignore[operator]
            cast(Any, model).config.use_cache = False

    @classmethod
    def from_pretrained(cls, name_or_path: str, dtype: torch.dtype = torch.float32, **kw: Any) -> HFPolicy:
        """float32 is the safe default: Adam on bf16/fp16 master weights loses small updates.
        Use bf16 only on CUDA hardware that supports it, accepting that trade-off."""
        from transformers import AutoModelForCausalLM

        return cls(AutoModelForCausalLM.from_pretrained(name_or_path, dtype=dtype), **kw)

    @staticmethod
    def _positions(mask: Tensor) -> Tensor:
        return (mask.long().cumsum(-1) - 1).clamp(min=0)

    def forward(self, ids: Tensor, attention_mask: Tensor | None = None) -> Tensor:
        pos = None if attention_mask is None else self._positions(attention_mask)
        return self.model(input_ids=ids, attention_mask=attention_mask, position_ids=pos, use_cache=False).logits  # type: ignore[no-any-return]

    @torch.no_grad()
    def generate_tokens(
        self,
        prompts: Tensor,
        prompt_mask: Tensor | None,
        max_new_tokens: int,
        temperature: float,
        eos_id: int | None,
        pad_id: int,
        generator: torch.Generator | None = None,
    ) -> tuple[Tensor, Tensor]:
        """Sample with a KV cache. Returns (tokens [B,C], mask [B,C]); mask is True up to and
        including EOS. Tokens after EOS are `pad_id`."""
        B = prompts.shape[0]
        mask = torch.ones_like(prompts) if prompt_mask is None else prompt_mask.to(prompts.dtype)
        pos = self._positions(mask)
        out = self.model(input_ids=prompts, attention_mask=mask, position_ids=pos, use_cache=True)
        past, logits, last = out.past_key_values, out.logits[:, -1], pos[:, -1]
        done = torch.zeros(B, dtype=torch.bool, device=prompts.device)
        toks, masks = [], []
        for t in range(max_new_tokens):
            probs = torch.softmax(logits.float() / temperature, -1)
            nxt = torch.multinomial(probs, 1, generator=generator).squeeze(-1)
            nxt = torch.where(done, torch.full_like(nxt, pad_id), nxt)
            masks.append(~done)
            toks.append(nxt)
            if eos_id is not None:
                done = done | (nxt == eos_id)
            if t + 1 < max_new_tokens:
                mask = torch.cat([mask, torch.ones_like(mask[:, :1])], dim=1)
                last = last + 1
                out = self.model(input_ids=nxt[:, None], attention_mask=mask,
                                 position_ids=last[:, None], past_key_values=past, use_cache=True)  # fmt: skip
                past, logits = out.past_key_values, out.logits[:, -1]
        return torch.stack(toks, 1), torch.stack(masks, 1)


def encode_prompts(tokenizer: Any, texts: list[str]) -> tuple[Tensor, Tensor]:
    """Left-pad prompts to a common length. Returns (input_ids, attention_mask)."""
    pad = tokenizer.pad_token_id
    if pad is None:
        raise ValueError("tokenizer has no pad_token_id; set tokenizer.pad_token first")
    ids = [list(tokenizer.encode(t)) for t in texts]
    P = max(len(x) for x in ids)
    inp = torch.tensor([[pad] * (P - len(x)) + x for x in ids])
    msk = torch.tensor([[0] * (P - len(x)) + [1] * len(x) for x in ids])
    return inp, msk


def text_reward(tokenizer: Any, fn: Callable[[str, str], float]) -> Callable[[Tensor, list[int]], float]:
    """Adapt fn(prompt_text, completion_text) -> reward into a GRPOTrainer RewardFn."""

    def reward(prompt_ids: Tensor, completion_ids: list[int]) -> float:
        return fn(tokenizer.decode(prompt_ids.tolist()), tokenizer.decode(completion_ids))

    return reward


def sandbox_code_reward(
    tokenizer: Any,
    sandbox: DockerSandbox,
    tests_for_prompt: Callable[[str], str],
    extract: Callable[[str], str] = lambda s: s,
    timeout_s: float = 10.0,
) -> Callable[[Tensor, list[int]], float]:
    """Reward 1.0 iff the decoded completion + prompt-specific tests exit 0 inside the sandbox."""

    def fn(prompt: str, completion: str) -> float:
        return make_code_scorer(sandbox, tests_for_prompt(prompt), timeout_s)(extract(completion))

    return text_reward(tokenizer, fn)
