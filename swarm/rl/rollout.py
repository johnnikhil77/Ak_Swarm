"""Group rollouts: prompts -> G sampled completions each (KV-cached) -> decoded texts."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
from torch import Tensor

from akswarm.rl.hf_policy import HFPolicy
from swarm.core.schemas import Task
from swarm.search.prompts import build_messages


def build_prompt_text(task: Task, tokenizer: Any) -> str:
    msgs = [m.model_dump() for m in build_messages(task, [], 0)]
    if getattr(tokenizer, "chat_template", None):
        return str(tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True))
    return "\n\n".join(f"{m['role']}: {m['content']}" for m in msgs) + "\n\nassistant:"


def encode_left_padded(tokenizer: Any, texts: list[str], max_tokens: int, pad_id: int) -> tuple[Tensor, Tensor]:
    """Tokenise, keep the LAST `max_tokens` tokens (the generation prompt must survive), left-pad."""
    ids = [list(tokenizer.encode(t, add_special_tokens=False))[-max_tokens:] for t in texts]
    P = max(len(x) for x in ids)
    inp = torch.tensor([[pad_id] * (P - len(x)) + x for x in ids])
    msk = torch.tensor([[0] * (P - len(x)) + [1] * len(x) for x in ids])
    return inp, msk


@dataclass
class GroupRollout:
    tasks: list[Task]               # N tasks, one per prompt row
    prompts: Tensor                 # [N, P] left-padded
    prompt_mask: Tensor             # [N, P]
    completions: Tensor             # [N*G, C]  (row i*G + j = j-th sample for prompt i)
    comp_mask: Tensor               # [N*G, C]  True up to and including EOS
    texts: list[str]                # decoded completions, len N*G
    group_size: int


class RolloutWorker:
    def __init__(self, policy: HFPolicy, tokenizer: Any, device: torch.device, group_size: int,
                 max_prompt_tokens: int, max_new_tokens: int, temperature: float,
                 eos_id: int | None, pad_id: int, generator: torch.Generator) -> None:
        self.policy, self.tok, self.device = policy, tokenizer, device
        self.G, self.max_prompt, self.max_new, self.temp = group_size, max_prompt_tokens, max_new_tokens, temperature
        self.eos_id, self.pad_id, self.gen = eos_id, pad_id, generator

    @torch.no_grad()
    def collect(self, tasks: list[Task]) -> GroupRollout:
        prompts, pmask = encode_left_padded(self.tok, [build_prompt_text(t, self.tok) for t in tasks],
                                            self.max_prompt, self.pad_id)
        prompts, pmask = prompts.to(self.device), pmask.to(self.device)
        rep = prompts.repeat_interleave(self.G, 0)
        rep_m = pmask.repeat_interleave(self.G, 0)
        comp, cmask = self.policy.generate_tokens(rep, rep_m, self.max_new, self.temp, self.eos_id, self.pad_id, self.gen)
        texts = [self.tok.decode(c[m].tolist()) for c, m in zip(comp, cmask, strict=True)]
        return GroupRollout(tasks, prompts, pmask, comp, cmask, texts, self.G)
