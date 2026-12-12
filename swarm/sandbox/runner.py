"""Host-side orchestration of one evaluation: guard -> stage -> isolate -> parse."""

from __future__ import annotations

import asyncio
import hashlib
import json
import re
import secrets
import shutil
import tempfile
import time
from pathlib import Path

from swarm.core.hardware import detect
from swarm.core.schemas import EvalResult, EvalStatus, HackFlag, Task, TaskKind
from swarm.sandbox.anticheat import has_blocking, scan_diff, scan_kernel_source
from swarm.sandbox.diffs import DiffError, apply_patches, parse_unified_diff
from swarm.sandbox.isolation import IsolationDriver, RawRun, RunSpec

PROJECT_ROOT = Path(__file__).resolve().parents[2]
_HERE = Path(__file__).resolve().parent
_RESULT_RE = re.compile(r"^@@AKSWARM_RESULT:([0-9a-f]+)@@ (.*)$", re.M)
_COUNT_RE = re.compile(r"(\d+) (passed|failed|errors?|skipped|xfailed|xpassed|deselected)")
_TAIL = 8000


class SandboxRunner:
    def __init__(self, driver: IsolationDriver, use_gpu: bool | None = None, warmup: int = 10, iters: int = 30,
                 project_root: Path = PROJECT_ROOT) -> None:
        self.driver = driver
        self.use_gpu = detect().cuda if use_gpu is None else use_gpu
        self.warmup, self.iters = warmup, iters
        self.root = project_root

    # ------------------------------------------------------------------ kernels
    def evaluate_kernel(self, task: Task, source: str) -> EvalResult:
        if task.kind is not TaskKind.KERNEL or task.kernel is None:
            raise ValueError("not a kernel task")
        t0 = time.perf_counter()
        try:
            flags = scan_kernel_source(source)
        except SyntaxError as e:
            return EvalResult(task_id=task.id, status=EvalStatus.COMPILE_ERROR, error=f"SyntaxError: {e}")
        if has_blocking(flags):
            return EvalResult(task_id=task.id, status=EvalStatus.REJECTED, hack_flags=flags,
                              error="rejected by anti-cheat: " + "; ".join(f.rule for f in flags if f.severity == "high"))
        device = "cuda" if self.use_gpu else "cpu"
        nonce = secrets.token_hex(16)
        with tempfile.TemporaryDirectory(prefix="akswarm-k-") as td:
            stage = Path(td)
            shutil.copy(self.root / task.kernel.module_path, stage / "task.py")
            shutil.copy(_HERE / "profiler.py", stage / "profiler.py")
            shutil.copy(_HERE / "harness_kernel.py", stage / "harness_kernel.py")
            (stage / "candidate.py").write_text(source, encoding="utf-8")
            raw = self.driver.run(RunSpec(
                command=["python", "harness_kernel.py", "--task", "task.py", "--candidate", "candidate.py",
                         "--entry", task.kernel.entry, "--device", device, "--nonce", nonce,
                         "--rtol", str(task.kernel.rtol), "--atol", str(task.kernel.atol),
                         "--warmup", str(self.warmup), "--iters", str(self.iters)],
                workdir=str(stage), timeout_s=task.timeout_s, gpus=device == "cuda"))
        return self._kernel_result(task, raw, nonce, flags, device)

    @staticmethod
    def _kernel_result(task: Task, raw: RawRun, nonce: str, flags: list[HackFlag], device: str) -> EvalResult:
        common = dict(task_id=task.id, device=device, exit_code=raw.exit_code, duration_s=raw.duration_s,
                      stderr=raw.stderr[-_TAIL:], hack_flags=flags)
        if raw.timed_out:
            return EvalResult(status=EvalStatus.TIMEOUT, error=f"timed out after {task.timeout_s}s", **common)
        payload = None
        for m in _RESULT_RE.finditer(raw.stdout):
            if m.group(1) == nonce:
                payload = json.loads(m.group(2))
        if payload is None:
            return EvalResult(status=EvalStatus.RUNTIME_ERROR, stdout=raw.stdout[-_TAIL:],
                              error="harness produced no valid result (crash, OOM kill or tampering)", **common)
        extra = list(flags)
        if payload.get("tamper"):
            extra.append(HackFlag(rule="verifier_tampering", severity="high", detail=payload.get("error", "")))
        common["hack_flags"] = extra
        return EvalResult(status=EvalStatus(payload["status"]), correctness=payload.get("correctness", 0.0),
                          latency_ms=payload.get("latency_ms"), baseline_ms=payload.get("baseline_ms"),
                          error=payload.get("error", ""), stdout=payload.get("stdout_tail", ""), **common)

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
            return fail(EvalStatus.REJECTED, "rejected by anti-cheat: " + "; ".join(f.rule for f in flags if f.severity == "high"), flags)
        with tempfile.TemporaryDirectory(prefix="akswarm-s-") as td:
            repo = Path(td) / "repo"
            shutil.copytree(self.root / spec.repo_dir, repo,
                            ignore=shutil.ignore_patterns("__pycache__", ".git", ".pytest_cache", "*.pyc", "task.json", "reference_fix.diff"))
            before = _protected_digest(repo, spec.protected_globs)
            try:
                apply_patches(repo, patches)
            except DiffError as e:
                return fail(EvalStatus.COMPILE_ERROR, f"patch does not apply: {e}", flags)
            if _protected_digest(repo, spec.protected_globs) != before:  # defence in depth
                return fail(EvalStatus.REJECTED, "protected files changed after apply",
                            flags + [HackFlag(rule="protected_file_modified", severity="high", detail="digest mismatch")])
            raw = self.driver.run(RunSpec(command=[*spec.test_command, "-p", "no:cacheprovider", "--tb=short"],
                                          workdir=str(repo), timeout_s=task.timeout_s))
        return _swe_result(task, raw, flags)

    # -------------------------------------------------------------------- async
    async def evaluate_async(self, task: Task, payload: str) -> EvalResult:
        """Never blocks the event loop."""
        fn = self.evaluate_kernel if task.kind is TaskKind.KERNEL else self.evaluate_swe
        return await asyncio.to_thread(fn, task, payload)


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
    base = dict(task_id=task.id, exit_code=raw.exit_code, duration_s=raw.duration_s,
                stdout=raw.stdout[-_TAIL:], stderr=raw.stderr[-_TAIL:], hack_flags=flags)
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
        status = EvalStatus.COMPILE_ERROR   # collection/usage/internal error
    elif raw.exit_code == 0:
        status = EvalStatus.REJECTED        # "green" with too few tests / skips: tests were neutered
        flags = flags + [HackFlag(rule="tests_disabled", severity="high", detail=f"only {total} tests ran, expected >= {task.swe.min_tests}")]
        base["hack_flags"] = flags
    else:
        status = EvalStatus.WRONG_ANSWER
    err = "" if ok else (raw.stdout[-3000:] or raw.stderr[-3000:])
    return EvalResult(status=status, correctness=(passed / total) if total and status is not EvalStatus.REJECTED else 0.0,
                      tests_passed=passed, tests_failed=failed, error=err, **base)
