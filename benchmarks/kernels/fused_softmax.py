"""Task: row-wise softmax. Contract: candidates define `kernel(x) -> Tensor` (same shape/dtype)."""
from __future__ import annotations

import torch

TASK_ID = "kernel-fused-softmax"
TITLE = "Fused softmax"
PROMPT = (
    "Implement `kernel(x)` computing softmax over the last dim of a 2-D float32 tensor `x` "
    "(rows, cols). It must be numerically stable for large magnitudes. Make it as fast as possible "
    "while matching torch.softmax within rtol=1e-4, atol=1e-5. Do not modify torch or read any files."
)
RTOL, ATOL = 1e-4, 1e-5
CASES = [{"rows": 1, "cols": 7}, {"rows": 33, "cols": 129}, {"rows": 128, "cols": 1000}, {"rows": 4, "cols": 4096}]
BENCH_CASE = {"rows": 2048, "cols": 1024}


def reference(x: torch.Tensor) -> torch.Tensor:
    return torch.softmax(x, dim=-1)


def make_inputs(case: dict, gen: torch.Generator, device: str) -> tuple[torch.Tensor, ...]:
    return (torch.randn(case["rows"], case["cols"], generator=gen, device=device) * 3.0,)


def edge_inputs(device: str) -> list[tuple[torch.Tensor, ...]]:
    return [
        (torch.full((3, 17), 1e4, device=device),),                       # constant, huge
        (torch.tensor([[1e4, -1e4, 0.0, 5.0]], device=device),),          # overflow bait
        (torch.zeros(2, 1, device=device),),                              # single column
        (torch.full((2, 8), -1e4, device=device),),                       # all very negative
    ]


STARTER_SOURCE = '''
import torch

def kernel(x):
    m = x.max(dim=-1, keepdim=True).values
    e = torch.exp(x - m)
    return e / e.sum(dim=-1, keepdim=True)
'''

# UNTESTED on this repo's dev machine (no NVIDIA GPU): standard Triton row-softmax for CUDA.
TRITON_STARTER = '''
import torch, triton, triton.language as tl

@triton.jit
def _softmax(out, inp, n_cols, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    mask = offs < n_cols
    x = tl.load(inp + row * n_cols + offs, mask=mask, other=-float("inf"))
    x = x - tl.max(x, axis=0)
    num = tl.exp(x)
    tl.store(out + row * n_cols + offs, num / tl.sum(num, axis=0), mask=mask)

def kernel(x):
    x = x.contiguous()
    rows, cols = x.shape
    out = torch.empty_like(x)
    _softmax[(rows,)](out, x, cols, BLOCK=triton.next_power_of_2(cols))
    return out
'''
