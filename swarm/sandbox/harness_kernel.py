"""Kernel verification harness. Runs INSIDE the isolation driver. Stdlib + torch only.

Order of operations matters for integrity:
  1. capture pristine torch comparison/timing primitives and open a private result channel;
  2. build ALL inputs from runtime-random seeds and compute reference outputs (candidate not yet loaded);
  3. import the candidate, run it on fresh clones, compare with the pristine allclose;
  4. only if fully correct, time candidate and reference on a larger case.
Output: one line `@@AKSWARM_RESULT:<nonce>@@ <json>` written to a dup of the original stdout fd.
"""

from __future__ import annotations

import argparse
import importlib.util
import io
import json
import os
import secrets
import sys
import traceback
from typing import Any

import torch

import profiler  # type: ignore[import-not-found]  # staged next to this file

_allclose = torch.allclose
_equal = torch.equal
_is_tensor = torch.is_tensor
_sync = torch.cuda.synchronize
MAX_ERR = 4000
POOL = 4


def _load(path: str, name: str):  # type: ignore[no-untyped-def]
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _tb() -> str:
    return traceback.format_exc()[-MAX_ERR:]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True)
    ap.add_argument("--candidate", required=True)
    ap.add_argument("--entry", default="kernel")
    ap.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    ap.add_argument("--nonce", required=True)
    ap.add_argument("--rtol", type=float, required=True)
    ap.add_argument("--atol", type=float, required=True)
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--iters", type=int, default=30)
    a = ap.parse_args()

    out_ch = os.fdopen(os.dup(1), "w")
    captured = io.StringIO()
    sys.stdout, sys.stderr = captured, captured

    def emit(**payload) -> None:  # type: ignore[no-untyped-def]
        payload.setdefault("device", a.device)
        payload["stdout_tail"] = captured.getvalue()[-2000:]
        out_ch.write(f"@@AKSWARM_RESULT:{a.nonce}@@ {json.dumps(payload)}\n")
        out_ch.flush()

    dev = a.device
    task = _load(a.task, "_task")
    seeds = [secrets.randbits(62) for _ in range(len(task.CASES) + 1)]
    gens = [torch.Generator(device=dev).manual_seed(s) for s in seeds]
    cases = [task.make_inputs(c, g, dev) for c, g in zip(task.CASES, gens)]
    cases += list(task.edge_inputs(dev))
    refs = [task.reference(*[t.clone() for t in c]) for c in cases]
    # Timing rotates through POOL distinct input sets (defeats pointer/content memoisation of one
    # input); a brand-new set is verified AFTER timing (defeats stale shape-keyed caches).
    pool = [task.make_inputs(task.BENCH_CASE, gens[-1], dev) for _ in range(POOL)]
    pool_refs = [task.reference(*[t.clone() for t in x]) for x in pool]
    final_in = task.make_inputs(task.BENCH_CASE, gens[-1], dev)
    final_ref = task.reference(*[t.clone() for t in final_in])
    snapshots = [[t.clone() for t in c] for c in cases]
    pool_snaps = [[t.clone() for t in x] for x in pool]
    final_snap = [t.clone() for t in final_in]
    reference_fn = task.reference
    del task

    try:
        cand = _load(a.candidate, "candidate_mod")
        fn = getattr(cand, a.entry)
        if not callable(fn):
            raise TypeError(f"`{a.entry}` is not callable")
    except BaseException:
        emit(status="compile_error", correctness=0.0, error=_tb(), seeds=seeds)
        return

    def check(inputs: Any, ref: Any, snap: Any) -> str | None:
        args = [t.clone() for t in inputs]
        out = fn(*args)
        if dev == "cuda":
            _sync()
        if not _is_tensor(out):
            return "output is not a tensor"
        if out.shape != ref.shape or out.dtype != ref.dtype or out.device.type != ref.device.type:
            return f"bad output meta: got {tuple(out.shape)}/{out.dtype}/{out.device}, want {tuple(ref.shape)}/{ref.dtype}/{ref.device}"
        if any(out.data_ptr() == t.data_ptr() for t in args):
            return "output aliases an input buffer"
        if not all(_equal(x, y) for x, y in zip(args, snap)):
            return "kernel mutated its inputs"
        if not _allclose(out, ref, rtol=a.rtol, atol=a.atol):
            diff = (out.double() - ref.double()).abs().max().item()
            return f"numerical mismatch: max abs err {diff:.3e} (rtol={a.rtol}, atol={a.atol})"
        return None

    passed, errors, raised = 0, [], False
    for inp, ref, snap in zip(cases, refs, snapshots):
        try:
            err = check(inp, ref, snap)
        except BaseException:
            raised = True
            err = _tb()
        if err is None:
            passed += 1
        else:
            errors.append(err)
    total = len(cases)

    if torch.allclose is not _allclose or torch.equal is not _equal or torch.cuda.synchronize is not _sync:
        emit(status="wrong_answer", correctness=0.0, error="verifier tampering detected", tamper=True, seeds=seeds)
        return
    if passed != total:
        emit(status="runtime_error" if raised else "wrong_answer", correctness=passed / total,
             error=errors[0][-MAX_ERR:], n_cases=total, seeds=seeds)
        return

    try:
        for x, r, sn in zip(pool, pool_refs, pool_snaps):
            berr = check(x, r, sn)
            if berr is not None:
                emit(status="wrong_answer", correctness=(total - 1) / total, error="bench case: " + berr, seeds=seeds)
                return
        cand_stats = profiler.measure_latency_ms(lambda i: fn(*pool[i % POOL]), dev, a.warmup, a.iters)
        base_stats = profiler.measure_latency_ms(lambda i: reference_fn(*pool[i % POOL]), dev, a.warmup, a.iters)
        ferr = check(final_in, final_ref, final_snap)
        if ferr is not None:
            emit(status="wrong_answer", correctness=(total - 1) / total, error="post-timing check: " + ferr, seeds=seeds)
            return
    except BaseException:
        emit(status="runtime_error", correctness=(total - 1) / total, error=_tb(), seeds=seeds)
        return
    emit(status="ok", correctness=1.0, latency_ms=cand_stats["median_ms"], baseline_ms=base_stats["median_ms"],
         n_cases=total, seeds=seeds)


if __name__ == "__main__":
    main()
