"""Toy policy for wiring checks (`scripts/run_grpo.py --toy`): a tiny RANDOM GPT-2 whose decoded token
statistics select between a correct and a wrong softmax kernel. Rewards come from the REAL sandbox, but
what is learned is only "emit more token 3" - a pipeline check, not a code model."""

from __future__ import annotations

import torch
from transformers import GPT2Config, GPT2LMHeadModel

from akswarm.rl.hf_policy import HFPolicy
from swarm.core.tasks import BENCH_ROOT, load_kernel_module
from swarm.search.dryrun import WRONG_KERNEL

VOCAB = 8
TOY_TASK_MODULE = "benchmarks/kernels/fused_softmax.py"


class ToyTokenizer:
    chat_template = None
    eos_token_id = None
    pad_token_id = 0

    def __init__(self) -> None:
        self.good = load_kernel_module(BENCH_ROOT.parent / TOY_TASK_MODULE).STARTER_SOURCE.strip("\n") + "\n"

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        return [ord(c) % VOCAB for c in text]

    def decode(self, ids: list[int]) -> str:
        frac = sum(i == 3 for i in ids) / max(len(ids), 1)
        body = self.good if frac >= 0.25 else WRONG_KERNEL
        return f"<think>toy</think>\n```python\n{body}```"


def build_toy_policy(seed: int = 0) -> HFPolicy:
    torch.manual_seed(seed)
    return HFPolicy(
        GPT2LMHeadModel(
            GPT2Config(
                vocab_size=VOCAB, n_positions=96, n_embd=32, n_layer=2, n_head=2, bos_token_id=None, eos_token_id=None
            )
        )
    )
