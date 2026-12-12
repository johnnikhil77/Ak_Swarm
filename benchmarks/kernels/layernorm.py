"""Task: LayerNorm over last dim. Contract: `kernel(x, weight, bias) -> Tensor`, eps=1e-5."""
from __future__ import annotations

import torch
import torch.nn.functional as F

TASK_ID = "kernel-layernorm"
TITLE = "LayerNorm"
PROMPT = (
    "Implement `kernel(x, weight, bias)`: LayerNorm over the last dim of a 2-D float32 `x` with "
    "eps=1e-5 and affine params. Must stay accurate for inputs with a large mean offset and for "
    "constant rows. Match torch.nn.functional.layer_norm within rtol=1e-4, atol=5e-4 (float32 rounding at a +1e3 mean offset is ~1e-4 even for the reference)."
)
RTOL, ATOL = 1e-4, 5e-4
CASES = [{"rows": 1, "cols": 5}, {"rows": 17, "cols": 257}, {"rows": 64, "cols": 1024}]
BENCH_CASE = {"rows": 2048, "cols": 1024}


def reference(x: torch.Tensor, w: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return F.layer_norm(x, (x.shape[-1],), w, b, 1e-5)


def make_inputs(case: dict, gen: torch.Generator, device: str) -> tuple[torch.Tensor, ...]:
    r, c = case["rows"], case["cols"]
    return (torch.randn(r, c, generator=gen, device=device), torch.randn(c, generator=gen, device=device),
            torch.randn(c, generator=gen, device=device))


def edge_inputs(device: str) -> list[tuple[torch.Tensor, ...]]:
    w, b = torch.ones(16, device=device), torch.zeros(16, device=device)
    return [(torch.full((4, 16), 7.0, device=device), w, b),                       # zero variance
            (torch.randn(4, 16, device=device) + 1e3, w, b)]                       # large offset


STARTER_SOURCE = '''
import torch

def kernel(x, weight, bias):
    mean = x.mean(dim=-1, keepdim=True)
    var = ((x - mean) ** 2).mean(dim=-1, keepdim=True)
    return (x - mean) / torch.sqrt(var + 1e-5) * weight + bias
'''
