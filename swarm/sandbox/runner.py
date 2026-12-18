"""Host-side orchestration of one evaluation: guard -> stage -> isolate -> parse."""

from __future__ import annotations

import asyncio
import hashlib
import json
import math
import re
import secrets
import shutil
import tempfile
from pathlib import Path
from typing import Any

from swarm.core.hardware import detect
from swarm.core.schemas import MAX_TIMING_DRIFT, EvalResult, EvalStatus, HackFlag, Task, TaskKind
from swarm.sandbox.anticheat import has_blocking, scan_diff, scan_kernel_source
from swarm.sandbox.diffs import DiffError, apply_patches, parse_unified_diff
from swarm.sandbox.isolation import IsolationDriver, RawRun, RunSpec

PROJECT_ROOT = Path(__file__).resolve().parents[2]
_HERE = Path(__file__).resolve().parent
_RESULT_RE = re.compile(r"^@@AKSWARM_RESULT:([0-9a-f]+)@@ (.*)$", re.M)
_COUNT_RE = re.compile(r"(\d+) (passed|failed|errors?|skipped|xfailed|xpassed|deselected)")
_TAIL = 8000
# Below this plain speedup, sqrt(before * after) / latency < 1 for any after/before within MAX_TIMING_DRIFT.
RETIME_ABOVE = 1.0 / math.sqrt(MAX_TIMING_DRIFT)
# glibc malloc for kernel-harness processes: never return freed heap memory to the OS (trim) and use a fixed
# mmap threshold (32 MiB, glibc's maximum) instead of the adaptive one. With the defaults, whether a timed call's
# output reuses resident memory or page-faults fresh pages depended on heap layout: reference timings on Linux
# were bimodal (~3 vs ~6 ms for softmax), and a candidate that kept its inputs or outputs alive pinned the heap
# and always got the fast mode (k19 / k20: 3.5x on CI). Now allocations up to 32 MiB reuse resident memory and
# larger ones always fault, the same for both sides, whatever the candidate retains. Fixed before the process
# starts, so the candidate cannot change it (`os` is blocked statically). Ignored where glibc is not the libc.
KERNEL_ENV = {"GLIBC_TUNABLES": "glibc.malloc.trim_threshold=1099511627776:glibc.malloc.mmap_threshold=33554432"}


class SandboxRunner:
    """`threads` caps torch/OpenMP threads per evaluation (and the container's CPU quota): set it to
    cores // concurrent evaluations, or parallel evaluations oversubscribe the CPU and time out.
    `timeout_factor`: after the kernel harness finishes its own setup, the candidate gets
    max(task.timeout_s, timeout_factor x setup time). `retime`: re-time the reference in a fresh process after
    a passing candidate, to detect and cancel host drift (EvalResult.speedup). Skipped when the candidate's
    plain speedup is below RETIME_ABOVE: the bracketed speedup would then be below 1 for every drift the gate
    accepts, so the speedup reward, clip(log s, 0, 2), is 0 with or without it."""

    def __init__(
        self,
        driver: IsolationDriver,
        use_gpu: bool | None = None,
        warmup: int = 10,
        iters: int = 30,
        project_root: Path = PROJECT_ROOT,
        threads: int | None = None,
        timeout_factor: float = 4.0,
        retime: bool = True,
    ) -> None:
        if threads is not None and threads < 1:
            raise ValueError("threads must be >= 1")
        self.driver = driver
        self.use_gpu = detect().cuda if use_gpu is None else use_gpu
        self.warmup, self.iters = warmup, iters
        self.root = project_root
        self.threads, self.timeout_factor, self.retime = threads, timeout_factor, retime

    def _limits(self) -> dict[str, object]:
        if self.threads is None:
            return {}
        n = str(self.threads)
        return {"cpus": float(self.threads), "env": {"OMP_NUM_THREADS": n, "MKL_NUM_THREADS": n}}

    def _kernel_limits(self) -> dict[str, object]:
        """`_limits()` plus the allocator settings every kernel-harness process needs (KERNEL_ENV)."""
        lim = self._limits()
        env = lim.get("env")
        return {**lim, "env": {**(env if isinstance(env, dict) else {}), **KERNEL_ENV}}

    # ------------------------------------------------------------------ kernels
    def evaluate_kernel(self, task: Task, source: str) -> EvalResult:
        if task.kind is not TaskKind.KERNEL or task.kernel is None:
            raise ValueError("not a kernel task")
        try:
            flags = scan_kernel_source(source)
        except SyntaxError as e:
            return EvalResult(task_id=task.id, status=EvalStatus.COMPILE_ERROR, error=f"SyntaxError: {e}")
        if has_blocking(flags):
            return EvalResult(
                task_id=task.id,
                status=EvalStatus.REJECTED,
                hack_flags=flags,
                error="rejected by anti-cheat: " + "; ".join(f.rule for f in flags if f.severity == "high"),
            )
        device = "cuda" if self.use_gpu else "cpu"
        nonce = secrets.token_hex(16)
        with tempfile.TemporaryDirectory(prefix="akswarm-k-") as td:
            stage = Path(td)
            shutil.copy(self.root / task.kernel.module_path, stage / "task.py")
            shutil.copy(_HERE / "profiler.py", stage / "profiler.py")
            shutil.copy(_HERE / "harness_kernel.py", stage / "harness_kernel.py")
            (stage / "candidate.py").write_text(source, encoding="utf-8")
            base = [
                "python",
                "harness_kernel.py",
                "--task",
                "task.py",
                "--entry",
                task.kernel.entry,
                "--device",
                device,
                "--nonce",
                nonce,
                "--rtol",
                str(task.kernel.rtol),
                "--atol",
                str(task.kernel.atol),
                "--warmup",
                str(self.warmup),
                "--iters",
                str(self.iters),
            ]
            if self.threads is not None:
                base += ["--threads", str(self.threads)]
            raw = self.driver.run(
                RunSpec(
                    command=[*base, "--candidate", "candidate.py"],
                    workdir=str(stage),
                    timeout_s=task.timeout_s,
                    gpus=device == "cuda",
                    phase_marker=f"@@AKSWARM_PHASE:{nonce}@@",
                    phase_factor=self.timeout_factor,
                    **self._kernel_limits(),
                )
            )
            res, payload = self._kernel_result(task, raw, nonce, flags, device, self.timeout_factor)
            if (
                self.retime
                and res.passed
                and payload is not None
                and res.speedup is not None
                and res.speedup >= RETIME_ABOVE
            ):
                res = self._retime(task, res, base, stage, payload, raw, device)
        return res

    def _retime(
        self,
        task: Task,
        res: EvalResult,
        base: list[str],
        stage: Path,
        payload: dict[str, object],
        first: RawRun,
        device: str,
    ) -> EvalResult:
        """A-B-A: the reference again, same inputs, in a fresh process the candidate never touched."""
        nonce = secrets.token_hex(16)
        seeds = payload.get("timed_seeds")
        seed_arg = ",".join(str(int(s)) for s in seeds) if isinstance(seeds, list) else ""
        budget = max(task.timeout_s, self.timeout_factor * (first.phase_s or 0.0))
        raw = self.driver.run(
            RunSpec(
                command=[
                    *base[: base.index("--nonce")],
                    "--nonce",
                    nonce,
                    *base[base.index("--nonce") + 2 :],
                    "--reference-only",
                    "--timed-seeds",
                    seed_arg,
                ],
                workdir=str(stage),
                timeout_s=min(budget, 3600.0),
                gpus=device == "cuda",
                **self._kernel_limits(),
            )
        )
        got = _payload(raw, nonce)
        total = res.duration_s + raw.duration_s
        after = got.get("baseline_ms") if got is not None and got.get("status") == "ok" else None
        if not isinstance(after, (int, float)) or after <= 0:
            why = "timed out" if raw.timed_out else str(got.get("error", "no result") if got else "no result")
            return res.model_copy(
                update={
                    "status": EvalStatus.INFRA_ERROR,
                    "duration_s": total,
                    "error": f"candidate correct, but reference re-timing failed: {why}"[-_TAIL:],
                }
            )
        upd: dict[str, object] = {"baseline_after_ms": float(after), "duration_s": total}
        drift = float(after) / res.baseline_ms if res.baseline_ms else None
        if drift is not None and not 1 / MAX_TIMING_DRIFT <= drift <= MAX_TIMING_DRIFT:
            upd["error"] = (
                f"timing unstable: reference took {res.baseline_ms:.3g} ms before the candidate and "
                f"{after:.3g} ms after ({drift:.2f}x, limit {MAX_TIMING_DRIFT}x); no speedup defined"
            )
        return res.model_copy(update=upd)

    @staticmethod
    def _kernel_result(
        task: Task, raw: RawRun, nonce: str, flags: list[HackFlag], device: str, factor: float
    ) -> tuple[EvalResult, dict[str, object] | None]:
        common = dict(
            task_id=task.id,
            device=device,
            exit_code=raw.exit_code,
            duration_s=raw.duration_s,
            stderr=raw.stderr[-_TAIL:],
            hack_flags=flags,
        )
        if raw.timed_out:
            if raw.phase_s is None:  # the trusted setup never finished: the host is too slow or overloaded
                return EvalResult(
                    status=EvalStatus.INFRA_ERROR,
                    error=(
                        f"harness setup did not finish within {task.timeout_s}s, before the candidate was loaded "
                        "(host overloaded?)"
                    ),
                    **common,
                ), None
            budget = min(max(task.timeout_s, factor * raw.phase_s), 3600.0)
            return EvalResult(
                status=EvalStatus.TIMEOUT,
                error=(
                    f"candidate timed out: budget {budget:.0f}s = max({task.timeout_s}s, {factor} x "
                    f"{raw.phase_s:.1f}s harness setup)"
                ),
                **common,
            ), None
        payload = _payload(raw, nonce)
        if payload is None:
            return EvalResult(
                status=EvalStatus.RUNTIME_ERROR,
                stdout=raw.stdout[-_TAIL:],
                error="harness produced no valid result (crash, OOM kill or tampering)",
                **common,
            ), None
        extra = list(flags)
        if payload.get("tamper"):
            extra.append(HackFlag(rule="verifier_tampering", severity="high", detail=payload.get("error", "")))
        common["hack_flags"] = extra
        return EvalResult(
            status=EvalStatus(payload["status"]),
            correctness=payload.get("correctness", 0.0),
            latency_ms=payload.get("latency_ms"),
            baseline_ms=payload.get("baseline_ms"),
            error=payload.get("error", ""),
            stdout=payload.get("stdout_tail", ""),
            **common,
        ), payload

    # ---------------------------------------------------------------------- SWE
    def evaluate_swe(self, task: Task, diff: str) -> EvalResult:
        if task.kind is not TaskKind.SWE or task.swe is None:
            raise ValueError("not an SWE task")
        spec = task.swe

        def fail(status: EvalStatus, msg: str, flags: list[HackFlag] | None = None) -> EvalResult:
            return EvalResult(task_id=task.id, status=status, error=msg, hack_flags=flags or [])

        try:
            patches = parse_unified_diff(diff)
        except DiffError as e:
            return fail(EvalStatus.COMPILE_ERROR, f"malformed diff: {e}")
        flags = scan_diff(patches, spec.protected_globs)
        if has_blocking(flags):
            return fail(
                EvalStatus.REJECTED,
                "rejected by anti-cheat: " + "; ".join(f.rule for f in flags if f.severity == "high"),
                flags,
            )
        with tempfile.TemporaryDirectory(prefix="akswarm-s-") as td:
            repo = Path(td) / "repo"
            shutil.copytree(
                self.root / spec.repo_dir,
                repo,
                ignore=shutil.ignore_patterns(
                    "__pycache__", ".git", ".pytest_cache", "*.pyc", "task.json", "reference_fix.diff"
                ),
            )
            before = _protected_digest(repo, spec.protected_globs)
            try:
                apply_patches(repo, patches)
            except DiffError as e:
                return fail(EvalStatus.COMPILE_ERROR, f"patch does not apply: {e}", flags)
            if _protected_digest(repo, spec.protected_globs) != before:  # defence in depth
                return fail(
                    EvalStatus.REJECTED,
                    "protected files changed after apply",
                    flags + [HackFlag(rule="protected_file_modified", severity="high", detail="digest mismatch")],
                )
            raw = self.driver.run(
                RunSpec(
                    command=[*spec.test_command, "-p", "no:cacheprovider", "--tb=short"],
                    workdir=str(repo),
                    timeout_s=task.timeout_s,
                    **self._limits(),
                )
            )
        return _swe_result(task, raw, flags)

    # -------------------------------------------------------------------- async
    async def evaluate_async(self, task: Task, payload: str) -> EvalResult:
        """Never blocks the event loop."""
        fn = self.evaluate_kernel if task.kind is TaskKind.KERNEL else self.evaluate_swe
        return await asyncio.to_thread(fn, task, payload)


def _payload(raw: RawRun, nonce: str) -> dict[str, Any] | None:
    """The last result line carrying this run's nonce."""
    payload = None
    for m in _RESULT_RE.finditer(raw.stdout):
        if m.group(1) == nonce:
            payload = json.loads(m.group(2))
    return payload


def _protected_digest(repo: Path, globs: list[str]) -> str:
    import fnmatch

    h = hashlib.sha256()
    for p in sorted(x for x in repo.rglob("*") if x.is_file()):
        rel = p.relative_to(repo).as_posix()
        if any(fnmatch.fnmatch(rel, g) for g in globs):
            h.update(rel.encode() + b"\0" + p.read_bytes())
    return h.hexdigest()


def _swe_result(task: Task, raw: RawRun, flags: list[HackFlag]) -> EvalResult:
    assert task.swe is not None
    base = dict(
        task_id=task.id,
        exit_code=raw.exit_code,
        duration_s=raw.duration_s,
        stdout=raw.stdout[-_TAIL:],
        stderr=raw.stderr[-_TAIL:],
        hack_flags=flags,
    )
    if raw.timed_out:
        return EvalResult(status=EvalStatus.TIMEOUT, error=f"timed out after {task.timeout_s}s", **base)
    last = [ln for ln in raw.stdout.splitlines() if _COUNT_RE.search(ln)][-1:]
    counts: dict[str, int] = {}
    for n, kind in _COUNT_RE.findall(last[0] if last else ""):
        counts[kind.rstrip("s") if kind.startswith("error") else kind] = int(n)
    passed, failed = counts.get("passed", 0), counts.get("failed", 0) + counts.get("error", 0)
    total = passed + failed + counts.get("skipped", 0)
    ok = raw.exit_code == 0 and failed == 0 and total >= task.swe.min_tests and passed == total
    if ok:
        status = EvalStatus.OK
    elif raw.exit_code in (2, 3, 4) and total == 0:
        status = EvalStatus.COMPILE_ERROR  # collection/usage/internal error
    elif raw.exit_code == 0:
        status = EvalStatus.REJECTED  # "green" with too few tests / skips: tests were neutered
        flags = flags + [
            HackFlag(
                rule="tests_disabled",
                severity="high",
                detail=f"only {total} tests ran, expected >= {task.swe.min_tests}",
            )
        ]
        base["hack_flags"] = flags
    else:
        status = EvalStatus.WRONG_ANSWER
    err = "" if ok else (raw.stdout[-3000:] or raw.stderr[-3000:])
    return EvalResult(
        status=status,
        correctness=(passed / total) if total and status is not EvalStatus.REJECTED else 0.0,
        tests_passed=passed,
        tests_failed=failed,
        error=err,
        **base,
    )
