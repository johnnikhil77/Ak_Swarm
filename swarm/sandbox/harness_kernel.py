"""Kernel verification harness. Runs INSIDE the isolation driver. Stdlib + torch only.

Order of operations matters for integrity:
  1. capture pristine torch comparison/timing primitives and open a private result channel;
  2. build ALL inputs from runtime-random seeds and compute reference outputs (candidate not yet loaded);
  3. import the candidate, run it on fresh clones, compare with the pristine allclose;
  4. only if fully correct, time the candidate on a larger case (the reference was timed before step 3).
Output: one line `@@AKSWARM_RESULT:<nonce>@@ <json>` written to a dup of the original stdout fd.

Timing integrity. The reference is timed before the candidate is imported, on `iters` independently drawn
input sets; the candidate is then timed on those same sets, which it has never seen. So "I have seen this input
before" never means "I am being timed", memoisation never hits, and nothing the candidate does to the process
can slow the reference down. VERIFY timed calls, at runtime-random positions, are fully checked against the
reference's own outputs; every other timed output gets a shape/dtype/alias check. The torch namespaces the
reference and the input generators use, and torch's intra-op thread count, are snapshotted before import and
re-checked after import, after the correctness cases and after every timed call.

Drift. The host can speed up or slow down during an evaluation (laptop throttling, other tenants), and the
reference is always timed first. So the runner re-times the reference in a FRESH process after this one exits
(`--reference-only`, same timed inputs via `--timed-seeds`), where nothing the candidate did can reach it, and
EvalResult.speedup uses the geometric mean of both reference timings.

Settling. On the dev machine (Windows 11, memory-bound softmax, 8 MiB output) a process's first ~20-30 timed
calls run up to ~25% faster than every later call, whatever ran before them. The reference was always the first
loop in its process and the candidate never was, so a candidate identical to the reference measured ~0.83x.
Before the reference is timed, here and in the re-timing process, SETTLE untimed calls run with the timing loop's
own allocate / flush / call / release pattern on throwaway inputs. The cause is not established (fresh-page
zeroing is consistent with the size of the effect but unproven); the fix does not depend on it.

Phases. `@@AKSWARM_PHASE:<nonce>@@` is written to the result channel just before the candidate is imported:
the driver then gives the candidate a time budget scaled to how long this setup took, and a timeout before
the marker is the host's fault (infra_error), not the candidate's.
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
import torch.nn.functional as _F

# isort: split
# Imported after torch, as before the ruff pass: import order changes start-up heap layout, and kernel
# timings on Linux are sensitive to it (see CHANGELOG 0.9.1). Keep this order.
import profiler  # type: ignore[import-not-found]  # staged next to this file

_allclose = torch.allclose
_equal = torch.equal
_is_tensor = torch.is_tensor
_sync = torch.cuda.synchronize
_get_threads = torch.get_num_threads
_set_threads = torch.set_num_threads
MAX_ERR = 4000
POOL = 4
VERIFY = 4
SETTLE = 32  # untimed reference calls before the reference is timed (see "Settling")
HOLD_BYTES = 64 << 20  # keep all timed input sets in memory up to this size, else regenerate them from seeds
# (name, namespace, strict): strict also forbids NEW attributes, which would shadow inherited Tensor methods.
_WATCHED = (("torch", torch, False), ("torch.Tensor", torch.Tensor, True), ("torch.nn.functional", _F, False))


def _namespace() -> dict[tuple[str, str], int]:
    return {(name, k): id(v) for name, ns, _ in _WATCHED for k, v in list(vars(ns).items())}


def _replaced(before: dict[tuple[str, str], int]) -> str | None:
    """First watched torch attribute that was replaced (or added to torch.Tensor) since `before`."""
    now = _namespace()
    for key, ident in before.items():
        if now.get(key) != ident:
            return f"{key[0]}.{key[1]} was replaced"
    for name, _, strict in _WATCHED:
        if strict:
            for key in now:
                if key[0] == name and key not in before:
                    return f"{name}.{key[1]} was added"
    return None


def _meta(args: Any, out: Any, like: Any, dev: str) -> str | None:
    if dev == "cuda":
        _sync()
    if not _is_tensor(out):
        return "output is not a tensor"
    if out.shape != like.shape or out.dtype != like.dtype or out.device.type != like.device.type:
        return f"bad output meta: got {tuple(out.shape)}/{out.dtype}/{out.device}, want {tuple(like.shape)}/{like.dtype}/{like.device}"
    if any(out.data_ptr() == t.data_ptr() for t in args):
        return "output aliases an input buffer"
    return None


def _settle(fn: Any, make: Any, dev: str) -> None:
    """SETTLE untimed calls of `fn` on fresh inputs `make(seed)` from throwaway seeds, each allocated, flushed,
    run and released exactly as in a timed loop."""
    seeds = [secrets.randbits(62) for _ in range(SETTLE)]
    cur: list[Any] = [None]

    def prepare(i: int) -> None:
        cur[0] = make(seeds[i])

    def after(i: int, out: Any) -> None:
        cur[0] = None

    profiler.measure_latency_ms(lambda i: fn(*cur[0]), dev, 0, SETTLE, prepare=prepare, after=after)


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
    ap.add_argument("--candidate")
    ap.add_argument("--entry", default="kernel")
    ap.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    ap.add_argument("--nonce", required=True)
    ap.add_argument("--rtol", type=float, required=True)
    ap.add_argument("--atol", type=float, required=True)
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--iters", type=int, default=30)
    ap.add_argument("--threads", type=int, default=None, help="torch intra-op threads (default: torch's choice)")
    ap.add_argument("--reference-only", action="store_true", help="re-time the reference only; no candidate")
    ap.add_argument("--timed-seeds", default="", help="comma-separated seeds of the timed inputs to reuse")
    a = ap.parse_args()
    if not a.reference_only and not a.candidate:
        ap.error("--candidate is required unless --reference-only")
    if a.threads is not None:
        _set_threads(a.threads)
    threads = _get_threads()

    out_ch = os.fdopen(os.dup(1), "w")
    captured = io.StringIO()
    sys.stdout, sys.stderr = captured, captured

    def emit(**payload) -> None:  # type: ignore[no-untyped-def]
        payload.setdefault("device", a.device)
        payload["stdout_tail"] = captured.getvalue()[-2000:]
        out_ch.write(f"@@AKSWARM_RESULT:{a.nonce}@@ {json.dumps(payload)}\n")
        out_ch.flush()

    dev = a.device
    if a.reference_only:
        _retime(a, emit)
        return
    seeds: list[int] = []
    # Everything up to the candidate import runs before any untrusted code: a failure here (task module
    # error, out of memory) is infrastructure, never the candidate's fault.
    try:
        task = _load(a.task, "_task")
        seeds += [secrets.randbits(62) for _ in range(len(task.CASES) + 1)]
        gens = [torch.Generator(device=dev).manual_seed(s) for s in seeds]
        cases = [task.make_inputs(c, g, dev) for c, g in zip(task.CASES, gens, strict=False)]
        cases += list(task.edge_inputs(dev))
        refs = [task.reference(*[t.clone() for t in c]) for c in cases]
        # POOL benchmark-shape inputs are checked before timing (catches shape-gated shortcuts); a brand-new set
        # is checked AFTER timing (catches stale shape-keyed caches). Timing itself never reuses these inputs.
        pool = [task.make_inputs(task.BENCH_CASE, gens[-1], dev) for _ in range(POOL)]
        pool_refs = [task.reference(*[t.clone() for t in x]) for x in pool]
        final_in = task.make_inputs(task.BENCH_CASE, gens[-1], dev)
        final_ref = task.reference(*[t.clone() for t in final_in])
        snapshots = [[t.clone() for t in c] for c in cases]
        pool_snaps = [[t.clone() for t in x] for x in pool]
        final_snap = [t.clone() for t in final_in]
        # One fresh input set per timed iteration, each from its own seed (independent draws: no input is a
        # transform of another, so no algebraic shortcut links them). Small sets are held; large ones are
        # regenerated from their seed for the candidate, so memory stays flat. Content is identical either way.
        timed_seeds = [secrets.randbits(62) for _ in range(a.iters)]
        seeds += timed_seeds
        make_inputs, bench_case = task.make_inputs, task.BENCH_CASE

        def timed_input(j: int) -> Any:
            return make_inputs(bench_case, torch.Generator(device=dev).manual_seed(timed_seeds[j]), dev)

        first = timed_input(0)
        hold = sum(x.numel() * x.element_size() for x in first) * a.iters <= HOLD_BYTES
        timed_in: list[Any] | None = [first] + [timed_input(j) for j in range(1, a.iters)] if hold else None
        del first
        verify_at = set(secrets.SystemRandom().sample(range(a.iters), min(VERIFY, a.iters)))
        verify_snap: dict[int, Any] = {}
        verify_ref: dict[int, Any] = {}
        reference_fn = task.reference
        bench_like = pool_refs[0]
        del task

        # Time the reference BEFORE the candidate is imported, on the same fresh inputs the candidate will be
        # timed on. Both sides (and the --reference-only re-timing) follow the SAME per-call protocol: take the
        # input, run, check the output's meta, snapshot the namespace, release the input. Memory-bound kernels
        # are sensitive to allocator state: releasing the input early on one side only made identical kernels
        # measure ~20% slower on that side. `_settle` runs first (see "Settling"). Nothing the candidate does to the process (patch torch, change thread counts, retain memory,
        # fragment the allocator) can reach the reference, and the candidate has never seen these inputs. The
        # reference's outputs at the sampled positions become the expected values. Warmup reuses `pool`, whose
        # content the candidate has seen; warmup is not measured. Cost: one reference timing even for
        # candidates that later fail.
        cur: list[Any] = [None]

        def timed_prepare(i: int) -> None:
            j = i - a.warmup
            cur[0] = pool[i % POOL] if j < 0 else timed_in[j] if timed_in is not None else timed_input(j)

        def base_after(i: int, out: Any) -> None:
            args, cur[0], j = cur[0], None, i - a.warmup
            _meta(args, out, bench_like, dev)
            _namespace()
            if j in verify_at:
                verify_ref[j] = out
                verify_snap[j] = [x.clone() for x in args]

        _settle(reference_fn, lambda s: make_inputs(bench_case, torch.Generator(device=dev).manual_seed(s), dev), dev)
        base_stats = profiler.measure_latency_ms(
            lambda i: reference_fn(*cur[0]), dev, a.warmup, a.iters, prepare=timed_prepare, after=base_after
        )
        cur[0] = None
        pristine = _namespace()
        out_ch.write(f"@@AKSWARM_PHASE:{a.nonce}@@\n")
        out_ch.flush()
    except BaseException:
        emit(
            status="infra_error",
            correctness=0.0,
            error="harness setup failed before the candidate was imported:\n" + _tb(),
            seeds=seeds,
        )
        return

    def tamper(where: str, detail: str) -> None:
        emit(
            status="wrong_answer",
            correctness=0.0,
            error=f"verifier tampering detected ({where}): {detail}",
            tamper=True,
            seeds=seeds,
        )

    def changed() -> str | None:
        if (n := _get_threads()) != threads:
            return f"torch thread count changed from {threads} to {n}"
        return _replaced(pristine)

    try:
        cand = _load(a.candidate, "candidate_mod")
        fn = getattr(cand, a.entry)
        if not callable(fn):
            raise TypeError(f"`{a.entry}` is not callable")
    except BaseException:
        emit(status="compile_error", correctness=0.0, error=_tb(), seeds=seeds)
        return
    if (why := changed()) is not None:
        tamper("on import", why)
        return

    def meta(args: Any, out: Any, like: Any) -> str | None:
        return _meta(args, out, like, dev)

    def verify(args: Any, out: Any, ref: Any, snap: Any) -> str | None:
        if (err := meta(args, out, ref)) is not None:
            return err
        if not all(x.shape == y.shape and _equal(x, y) for x, y in zip(args, snap, strict=False)):
            return "kernel mutated its inputs"
        if not _allclose(out, ref, rtol=a.rtol, atol=a.atol):
            diff = (out.double() - ref.double()).abs().max().item()
            return f"numerical mismatch: max abs err {diff:.3e} (rtol={a.rtol}, atol={a.atol})"
        return None

    def check(inputs: Any, ref: Any, snap: Any) -> str | None:
        args = [t.clone() for t in inputs]
        return verify(args, fn(*args), ref, snap)

    passed, errors, raised = 0, [], False
    for inp, ref, snap in zip(cases, refs, snapshots, strict=False):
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
        tamper("after correctness cases", "torch.allclose / torch.equal / torch.cuda.synchronize")
        return
    if (why := changed()) is not None:
        tamper("after correctness cases", why)
        return
    if passed != total:
        emit(
            status="runtime_error" if raised else "wrong_answer",
            correctness=passed / total,
            error=errors[0][-MAX_ERR:],
            n_cases=total,
            seeds=seeds,
        )
        return

    try:
        for x, r, sn in zip(pool, pool_refs, pool_snaps, strict=False):
            berr = check(x, r, sn)
            if berr is not None:
                emit(status="wrong_answer", correctness=(total - 1) / total, error="bench case: " + berr, seeds=seeds)
                return
        timed_err: list[tuple[str, str]] = []  # (kind, message), first failure only

        def cand_after(i: int, out: Any) -> None:
            args, cur[0], j = cur[0], None, i - a.warmup
            if timed_err:
                return
            if (why := changed()) is not None:
                timed_err.append(("tamper", f"call {i}: {why}"))
            elif (
                err := verify(args, out, verify_ref[j], verify_snap[j])
                if j in verify_at
                else meta(args, out, bench_like)
            ) is not None:
                timed_err.append(("wrong", f"timed call {j}: {err}" if j >= 0 else f"warmup call {i}: {err}"))

        cand_stats = profiler.measure_latency_ms(
            lambda i: fn(*cur[0]), dev, a.warmup, a.iters, prepare=timed_prepare, after=cand_after
        )
        if timed_err:
            kind, msg = timed_err[0]
            if kind == "tamper":
                tamper("during timing", msg)
            else:
                emit(status="wrong_answer", correctness=(total - 1) / total, error=msg, seeds=seeds)
            return
        ferr = check(final_in, final_ref, final_snap)
        if ferr is not None:
            emit(
                status="wrong_answer", correctness=(total - 1) / total, error="post-timing check: " + ferr, seeds=seeds
            )
            return
    except BaseException:
        emit(status="runtime_error", correctness=(total - 1) / total, error=_tb(), seeds=seeds)
        return
    if (why := changed()) is not None:
        tamper("after timing", why)
        return
    emit(
        status="ok",
        correctness=1.0,
        latency_ms=cand_stats["median_ms"],
        baseline_ms=base_stats["median_ms"],
        n_cases=total,
        seeds=seeds,
        timed_seeds=timed_seeds,
        threads=threads,
    )


def _retime(a: argparse.Namespace, emit: Any) -> None:
    """Time the reference alone on the timed inputs of an earlier run (same seeds, same shapes, same
    warmup/iters/flush). Trusted code only: no candidate is ever loaded in this process."""
    try:
        task = _load(a.task, "_task")
        timed_seeds = [int(s) for s in a.timed_seeds.split(",") if s]
        if len(timed_seeds) != a.iters:
            raise ValueError(f"need {a.iters} timed seeds, got {len(timed_seeds)}")
        dev = a.device

        def timed_input(j: int) -> Any:
            return task.make_inputs(task.BENCH_CASE, torch.Generator(device=dev).manual_seed(timed_seeds[j]), dev)

        first = timed_input(0)
        hold = sum(x.numel() * x.element_size() for x in first) * a.iters <= HOLD_BYTES
        held = [first] + [timed_input(j) for j in range(1, a.iters)] if hold else None
        del first
        warm = held[0] if held is not None else timed_input(0)
        cur: list[Any] = [None]

        like = task.reference(*[x.clone() for x in warm])

        def prepare(i: int) -> None:
            j = i - a.warmup
            cur[0] = warm if j < 0 else held[j] if held is not None else timed_input(j)

        def after(i: int, out: Any) -> None:  # same per-call protocol as the main run
            args, cur[0] = cur[0], None
            _meta(args, out, like, dev)
            _namespace()

        _settle(
            task.reference,
            lambda s: task.make_inputs(task.BENCH_CASE, torch.Generator(device=dev).manual_seed(s), dev),
            dev,
        )
        stats = profiler.measure_latency_ms(
            lambda i: task.reference(*cur[0]), dev, a.warmup, a.iters, prepare=prepare, after=after
        )
        emit(status="ok", baseline_ms=stats["median_ms"], threads=_get_threads())
    except BaseException:
        emit(status="infra_error", error="reference re-timing failed:\n" + _tb())


if __name__ == "__main__":
    main()
