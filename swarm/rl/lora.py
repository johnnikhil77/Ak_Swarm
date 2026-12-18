"""Model loading and LoRA/QLoRA wiring (PEFT). The reference policy for KL is the base model:
with LoRA it is the same weights with the adapter disabled (no second copy in memory)."""

from __future__ import annotations

import copy
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

import torch
from torch import nn

from akswarm.rl.hf_policy import HFPolicy
from swarm.rl.config import GRPOTrainConfig, LoRASettings


def apply_lora(model: nn.Module, s: LoRASettings) -> nn.Module:
    from peft import LoraConfig, get_peft_model

    pc = LoraConfig(
        r=s.r, lora_alpha=s.alpha, lora_dropout=s.dropout, target_modules=s.target_modules, task_type="CAUSAL_LM"
    )
    return get_peft_model(model, pc)


def load_policy(cfg: GRPOTrainConfig) -> tuple[HFPolicy, Any]:
    """Download (HF Hub) and wrap the model + tokenizer. QLoRA path is UNTESTED (no CUDA here)."""
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(cfg.model_name)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    dtype = getattr(torch, cfg.dtype)
    model: Any
    if cfg.lora.quantize_4bit:
        if not torch.cuda.is_available():
            raise RuntimeError("quantize_4bit (QLoRA) requires CUDA")
        from peft import prepare_model_for_kbit_training
        from transformers import BitsAndBytesConfig

        q = BitsAndBytesConfig(  # type: ignore[no-untyped-call]
            load_in_4bit=True, bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_quant_type="nf4"
        )
        model = AutoModelForCausalLM.from_pretrained(cfg.model_name, quantization_config=q)
        model = prepare_model_for_kbit_training(model)  # type: ignore[no-untyped-call]
    else:
        model = AutoModelForCausalLM.from_pretrained(cfg.model_name, dtype=dtype)
    if cfg.lora.enabled:
        model = apply_lora(model, cfg.lora)
    return HFPolicy(model), tok


class ReferenceProvider:
    """Yields the module whose forward gives reference-policy log-probs."""

    def __init__(self, policy: HFPolicy, lora_enabled: bool) -> None:
        self.policy = policy
        self.copy: HFPolicy | None = None
        if not lora_enabled:
            self.copy = copy.deepcopy(policy).eval()
            for p in self.copy.parameters():
                p.requires_grad_(False)

    @contextmanager
    def use(self) -> Iterator[nn.Module]:
        if self.copy is not None:
            yield self.copy
        else:
            with self.policy.model.disable_adapter():  # type: ignore[operator]
                yield self.policy
