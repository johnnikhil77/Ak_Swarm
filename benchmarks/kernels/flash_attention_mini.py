"""Task: causal attention. Contract: `kernel(q, k, v) -> Tensor`, shapes [B, H, T, D]."""

from __future__ import annotations

import torch
import torch.nn.functional as F

TASK_ID = "kernel-flash-attention-mini"
TITLE = "FlashAttention-mini (causal)"
PROMPT = (
    "Implement `kernel(q, k, v)`: causal scaled-dot-product attention for float32 tensors of shape "
    "[B, H, T, D] (scale 1/sqrt(D)). Match torch scaled_dot_product_attention(is_causal=True) within "
    "rtol=1e-3, atol=1e-4. Memory-efficient (tiled/online-softmax) solutions are preferred."
)
RTOL, ATOL = 1e-3, 1e-4
CASES = [{"b": 1, "h": 1, "t": 1, "d": 8}, {"b": 2, "h": 2, "t": 33, "d": 16}, {"b": 1, "h": 4, "t": 128, "d": 32}]
BENCH_CASE = {"b": 4, "h": 8, "t": 256, "d": 64}


def reference(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    return F.scaled_dot_product_attention(q, k, v, is_causal=True)


def make_inputs(case: dict, gen: torch.Generator, device: str) -> tuple[torch.Tensor, ...]:
    s = (case["b"], case["h"], case["t"], case["d"])
    return tuple(torch.randn(*s, generator=gen, device=device) for _ in range(3))


def edge_inputs(device: str) -> list[tuple[torch.Tensor, ...]]:
    big = torch.randn(1, 1, 16, 8, device=device) * 30.0
    return [(big, big.clone(), torch.randn(1, 1, 16, 8, device=device))]


STARTER_SOURCE = """
import math
import torch

def kernel(q, k, v):
    t, d = q.shape[-2], q.shape[-1]
    scores = (q @ k.transpose(-1, -2)) / math.sqrt(d)
    mask = torch.triu(torch.ones(t, t, dtype=torch.bool, device=q.device), diagonal=1)
    scores = scores.masked_fill(mask, float("-inf"))
    return torch.softmax(scores, dim=-1) @ v
"""
