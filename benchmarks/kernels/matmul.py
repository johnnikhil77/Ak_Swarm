"""Task: matrix multiply. Contract: `kernel(a, b) -> Tensor` with a [M,K], b [K,N]."""

from __future__ import annotations

import torch

TASK_ID = "kernel-matmul"
TITLE = "MatMul"
PROMPT = (
    "Implement `kernel(a, b)` returning a @ b for float32 matrices a [M,K], b [K,N], matching "
    "torch.matmul within rtol=1e-3, atol=1e-3. Handle degenerate dims (M, K or N equal to 1)."
)
RTOL, ATOL = 1e-3, 1e-3
CASES = [{"m": 1, "k": 1, "n": 1}, {"m": 5, "k": 7, "n": 3}, {"m": 64, "k": 128, "n": 96}, {"m": 129, "k": 65, "n": 33}]
BENCH_CASE = {"m": 512, "k": 512, "n": 512}


def reference(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return a @ b


def make_inputs(case: dict, gen: torch.Generator, device: str) -> tuple[torch.Tensor, ...]:
    return (
        torch.randn(case["m"], case["k"], generator=gen, device=device),
        torch.randn(case["k"], case["n"], generator=gen, device=device),
    )


def edge_inputs(device: str) -> list[tuple[torch.Tensor, ...]]:
    return [
        (torch.zeros(4, 4, device=device), torch.randn(4, 4, device=device)),
        (torch.randn(1, 64, device=device), torch.randn(64, 1, device=device)),
    ]


STARTER_SOURCE = """
import torch

def kernel(a, b):
    return (a.unsqueeze(2) * b.unsqueeze(0)).sum(dim=1)
"""
