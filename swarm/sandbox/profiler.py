"""Latency measurement. Self-contained (stdlib + torch): it is copied into the sandbox with the harness.

CUDA: torch.cuda.Event(enable_timing=True) around each call, warmup iterations first, and the L2
cache flushed (large buffer write) before every timed iteration. CPU: perf_counter_ns with the same
warmup and a last-level-cache flush. Names are bound at import time so a candidate patching `time` or
`torch.cuda` later cannot alter measurement.
"""

from __future__ import annotations

import statistics
from time import perf_counter_ns as _now_ns
from typing import Any

import torch

_Event: Any = torch.cuda.Event if hasattr(torch.cuda, "Event") else None
_sync = torch.cuda.synchronize
_empty = torch.empty


def flush_cache(device: str, nbytes: int | None = None) -> torch.Tensor:
    """Write a buffer larger than L2 (GPU, default 256 MiB) / LLC (CPU, default 128 MiB)."""
    if device == "cuda":
        buf = _empty(nbytes or (256 << 20), dtype=torch.int8, device="cuda")
    else:
        buf = _empty(nbytes or (128 << 20), dtype=torch.int8)
    buf.zero_()
    return buf


def measure_latency_ms(  # type: ignore[no-untyped-def]
    fn,
    device: str,
    warmup: int = 10,
    iters: int = 30,
    flush: bool = True,
    prepare=None,
    after=None,
) -> dict[str, float]:
    """`fn(i)` is called with a running call index (warmup calls included).

    `prepare(i)` runs before call i and `after(i, output)` after it, both OUTSIDE the timed region: the
    caller builds the inputs for each call in `prepare` and verifies the output in `after`.
    """
    if iters < 1 or warmup < 0:
        raise ValueError("iters must be >= 1 and warmup >= 0")
    call = 0
    for _ in range(warmup):
        if prepare is not None:
            prepare(call)
        out = fn(call)
        if after is not None:
            after(call, out)
        call += 1
    if device == "cuda":
        _sync()
    samples: list[float] = []
    for _ in range(iters):
        if prepare is not None:
            prepare(call)
        if flush:
            flush_cache(device)
        if device == "cuda":
            assert _Event is not None
            if prepare is not None:
                _sync()  # input generation must not overlap the timed region
            start, end = _Event(enable_timing=True), _Event(enable_timing=True)
            start.record()
            out = fn(call)
            end.record()
            _sync()
            samples.append(start.elapsed_time(end))
        else:
            t0 = _now_ns()
            out = fn(call)
            samples.append((_now_ns() - t0) / 1e6)
        if after is not None:
            after(call, out)
        del out
        call += 1
    return {
        "median_ms": statistics.median(samples),
        "mean_ms": statistics.fmean(samples),
        "min_ms": min(samples),
        "max_ms": max(samples),
        "iters": float(iters),
    }
