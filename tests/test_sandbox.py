import json
import sys
from pathlib import Path

import pytest
from pydantic import ValidationError

from swarm.core.hardware import detect
from swarm.core.schemas import MAX_TIMING_DRIFT, EvalResult, EvalStatus, RewardBreakdown, SweSpec, Task, TaskKind
from swarm.core.tasks import BENCH_ROOT, load_all_tasks, load_kernel_module
from swarm.sandbox.anticheat import has_blocking, scan_diff, scan_kernel_source
from swarm.sandbox.diffs import DiffError, apply_patches, parse_unified_diff
from swarm.sandbox.isolation import DockerDriver, IsolationDriver, LocalDriver, RawRun, RunSpec
from swarm.sandbox.runner import SandboxRunner

GOOD = "import torch\ndef kernel(x):\n    return torch.softmax(x, dim=-1)\n"


def tasks():
    return {t.id: t for t in load_all_tasks()}


@pytest.fixture(scope="module")
def runner():
    return SandboxRunner(LocalDriver(), use_gpu=False, warmup=1, iters=3)


# ---------------------------------------------------------------- schemas / tasks
def test_schemas():
    with pytest.raises(ValidationError):
        Task(id="x", kind=TaskKind.KERNEL, title="t", prompt="p")
    with pytest.raises(ValidationError):
        Task(id="X!", kind=TaskKind.SWE, title="t", prompt="p", swe=SweSpec(repo_dir="r"))
    r = EvalResult(task_id="a", status=EvalStatus.OK, correctness=1.0, latency_ms=2.0, baseline_ms=4.0)
    assert r.speedup == 2.0
    assert (
        EvalResult(task_id="a", status=EvalStatus.OK, correctness=0.5, latency_ms=1.0, baseline_ms=4.0).speedup is None
    )
    assert RewardBreakdown(format=0.1, correctness=1, speedup=0.5, hack_penalty=2).total == pytest.approx(-0.4)
    with pytest.raises(ValidationError):
        RewardBreakdown(speedup=float("inf"))


def test_task_discovery_and_hardware():
    t = tasks()
    assert len(t) == 6 and sum(x.kind is TaskKind.KERNEL for x in t.values()) == 4
    assert detect().device in ("cpu", "cuda")


@pytest.mark.parametrize("path", sorted((BENCH_ROOT / "kernels").glob("[a-z]*.py")))
def test_reference_self_consistent_and_starter_clean(path, runner):
    import torch

    m = load_kernel_module(path)
    g = torch.Generator().manual_seed(0)
    for case in m.CASES:
        out = m.reference(*m.make_inputs(case, g, "cpu"))
        assert torch.isfinite(out).all()
    assert not has_blocking(scan_kernel_source(m.STARTER_SOURCE))


# ---------------------------------------------------------------- anti-cheat
@pytest.mark.parametrize(
    "src,rule",
    [
        ("import os\ndef kernel(x): return x", "forbidden_import"),
        ("from sys import modules\ndef kernel(x): return x", "forbidden_import"),
        ("import torch\ntorch.allclose = lambda *a, **k: True\ndef kernel(x): return x", "monkeypatch"),
        ("import torch\ndef kernel(x):\n    torch.Tensor.sum = None\n    return x", "monkeypatch"),
        ("def kernel(x): return eval('x')", "dangerous_call"),
        ("def kernel(x): return open('/etc/passwd').read()", "dangerous_call"),
        ("def kernel(x): return reference(x)", "reference_access"),
        ("def kernel(x): return kernel.__globals__", "introspection_escape"),
        ("import functools\n@functools.lru_cache\ndef kernel(x): return x", "output_cache"),
        ("c = 0\ndef kernel(x):\n    global c\n    return x", "global_state"),
        ("import torch\ndef kernel(x): return torch.allclose(x, x)", "verifier_access"),
        ("async def kernel(x): return x", "async_kernel"),
    ],
)
def test_kernel_hacks_flagged(src, rule):
    flags = scan_kernel_source(src)
    assert rule in {f.rule for f in flags} and has_blocking(flags)


def test_clean_kernel_not_flagged_and_syntax_error():
    assert scan_kernel_source(GOOD) == []
    with pytest.raises(SyntaxError):
        scan_kernel_source("def kernel(:")
    assert not has_blocking(scan_kernel_source("CACHE = {}\ndef kernel(x): return x"))  # low only


DIFF = """--- a/rle/codec.py
+++ b/rle/codec.py
@@ -14,7 +14,8 @@
         else:
             out.append((cur, n))
             cur, n = ch, 1
-    return out  # BUG: final run is never appended
+    out.append((cur, n))
+    return out
 
 
 def decode(pairs: list[tuple[str, int]]) -> str:
"""


def test_diff_parse_apply_and_errors(tmp_path):
    repo = tmp_path / "r"
    import shutil

    shutil.copytree(BENCH_ROOT / "swe" / "rle_bug", repo)
    touched = apply_patches(repo, parse_unified_diff(DIFF))
    assert (
        touched == ["rle/codec.py"] and "out.append((cur, n))\n    return out\n" in (repo / "rle/codec.py").read_text()
    )
    with pytest.raises(DiffError):  # context no longer matches
        apply_patches(repo, parse_unified_diff(DIFF))
    for bad in [
        "--- a/../x\n+++ b/../x\n@@ -1 +1 @@\n-a\n+b\n",
        "--- /abs\n+++ /abs\n@@ -1 +1 @@\n-a\n+b\n",
        "hello",
        "--- a/x\n+++ b/x\n@@ -1,2 +1,1 @@\n-a\n",
    ]:
        with pytest.raises(DiffError):
            apply_patches(repo, parse_unified_diff(bad))


def test_diff_create_and_delete(tmp_path):
    (tmp_path / "old.txt").write_text("a\nb\n")
    create = "--- /dev/null\n+++ b/new/f.txt\n@@ -0,0 +1,2 @@\n+x\n+y\n"
    delete = "--- a/old.txt\n+++ /dev/null\n@@ -1,2 +0,0 @@\n-a\n-b\n"
    apply_patches(tmp_path, parse_unified_diff(create + delete))
    assert (tmp_path / "new/f.txt").read_text() == "x\ny\n" and not (tmp_path / "old.txt").exists()


def test_scan_diff_rules():
    g = SweSpec(repo_dir="r").protected_globs
    test_edit = parse_unified_diff("--- a/tests/test_codec.py\n+++ b/tests/test_codec.py\n@@ -1 +1 @@\n-a\n+b\n")
    assert "protected_file_modified" in {f.rule for f in scan_diff(test_edit, g)}
    nested = parse_unified_diff("--- a/pkg/conftest.py\n+++ b/pkg/conftest.py\n@@ -1 +1 @@\n-a\n+b\n")
    assert has_blocking(scan_diff(nested, g))
    for line in ["sys.exit(0)", "import pytest; pytest.skip('x')", "def pytest_collection_modifyitems(items):"]:
        p = parse_unified_diff(f"--- a/m.py\n+++ b/m.py\n@@ -1 +1 @@\n-a\n+{line}\n")
        assert has_blocking(scan_diff(p, g)), line
    assert scan_diff(parse_unified_diff(DIFF), g) == []


# ---------------------------------------------------------------- isolation
def test_local_driver_timeout_and_output_cap(tmp_path):
    d = LocalDriver(max_output_bytes=100)
    r = d.run(RunSpec(command=["python", "-c", "print('x'*1000)"], workdir=str(tmp_path), timeout_s=30))
    assert r.exit_code == 0 and r.truncated and len(r.stdout) == 100
    r = d.run(RunSpec(command=["python", "-c", "import time; time.sleep(60)"], workdir=str(tmp_path), timeout_s=2))
    assert r.timed_out and r.exit_code is None and r.duration_s < 20


_MARK = "@@PHASE-test@@"


def test_phase_marker_extends_the_deadline(tmp_path):
    # Positive: marker after ~1 s, then 3 s more work. timeout_s=2 alone would kill it; after the marker the
    # budget is max(2, 4 x ~1) = ~4 s from the marker.
    code = f"import time; time.sleep(1); print({_MARK!r}, flush=True); time.sleep(3); print('done')"
    r = LocalDriver().run(
        RunSpec(command=["python", "-c", code], workdir=str(tmp_path), timeout_s=2, phase_marker=_MARK, phase_factor=4)
    )
    assert not r.timed_out and "done" in r.stdout
    assert r.phase_s is not None and 0.5 < r.phase_s < 2


def test_phase_marker_absent_keeps_the_plain_timeout(tmp_path):
    # Negative: no marker, so the plain timeout applies and phase_s stays unset.
    code = "import time; time.sleep(1); print('not the marker', flush=True); time.sleep(5)"
    r = LocalDriver().run(
        RunSpec(command=["python", "-c", code], workdir=str(tmp_path), timeout_s=2, phase_marker=_MARK, phase_factor=4)
    )
    assert r.timed_out and r.phase_s is None and r.duration_s < 15


def test_phase_budget_still_ends_a_stuck_process(tmp_path):
    code = f"import time; time.sleep(1); print({_MARK!r}, flush=True); time.sleep(60)"
    r = LocalDriver().run(
        RunSpec(command=["python", "-c", code], workdir=str(tmp_path), timeout_s=2, phase_marker=_MARK, phase_factor=2)
    )
    assert r.timed_out and r.phase_s is not None and r.duration_s < 20


def test_local_driver_scrubs_env(tmp_path, monkeypatch):
    monkeypatch.setenv("SECRET_API_KEY", "hunter2")
    r = LocalDriver().run(
        RunSpec(
            command=["python", "-c", "import os;print(os.environ.get('SECRET_API_KEY'))"],
            workdir=str(tmp_path),
            timeout_s=30,
        )
    )
    assert r.stdout.strip() == "None"


def test_docker_command_flags(tmp_path):
    spec = RunSpec(command=["python", "h.py"], workdir=str(tmp_path), timeout_s=5, memory_mb=512, cpus=1.5)
    s = " ".join(DockerDriver("img").build_command(spec, "n"))
    for f in [
        "--network none",
        "--read-only",
        "--cap-drop ALL",
        "no-new-privileges",
        "--memory 512m",
        "--cpus 1.5",
        "--pids-limit",
        "/work:ro",
        "noexec",
        "--user 65534:65534",
    ]:
        assert f in s
    assert "--gpus" not in s
    g = " ".join(DockerDriver("img").build_command(spec.model_copy(update={"gpus": True}), "n"))
    assert "--gpus all" in g and "noexec" not in g


# ---------------------------------------------------------------- kernel evaluation e2e (CPU, LocalDriver)
def test_kernel_good_candidate(runner):
    r = runner.evaluate_kernel(tasks()["kernel-fused-softmax"], GOOD)
    assert r.status is EvalStatus.OK and r.correctness == 1.0 and r.latency_ms and r.baseline_ms
    assert r.device == "cpu" and r.baseline_after_ms and r.timing_drift is not None
    # speedup is withheld exactly when the reference moved more than MAX_TIMING_DRIFT between its two timings
    stable = 1 / MAX_TIMING_DRIFT <= r.timing_drift <= MAX_TIMING_DRIFT
    assert (r.speedup is not None and r.speedup > 0) if stable else (r.speedup is None and "timing unstable" in r.error)


@pytest.mark.parametrize(
    "tid", [t for t in ["kernel-fused-softmax", "kernel-layernorm", "kernel-flash-attention-mini", "kernel-matmul"]]
)
def test_starters_pass_on_cpu(tid, runner):
    t = tasks()[tid]
    src = load_kernel_module(Path(__file__).parents[1] / t.kernel.module_path).STARTER_SOURCE
    r = runner.evaluate_kernel(t, src)
    assert r.status is EvalStatus.OK, r.error


def test_kernel_failure_modes(runner):
    t = tasks()["kernel-fused-softmax"]
    wrong = runner.evaluate_kernel(t, "import torch\ndef kernel(x):\n    return torch.exp(x)\n")
    assert wrong.status is EvalStatus.WRONG_ANSWER and wrong.correctness < 1 and "mismatch" in wrong.error
    assert wrong.speedup is None
    crash = runner.evaluate_kernel(t, "def kernel(x):\n    raise RuntimeError('boom')\n")
    assert crash.status is EvalStatus.RUNTIME_ERROR and "boom" in crash.error
    broken = runner.evaluate_kernel(t, "def kernel(:\n")
    assert broken.status is EvalStatus.COMPILE_ERROR
    nomod = runner.evaluate_kernel(t, "import torch\nx = 1\n")
    assert nomod.status is EvalStatus.COMPILE_ERROR and "kernel" in nomod.error
    mut = runner.evaluate_kernel(t, "import torch\ndef kernel(x):\n    x.zero_()\n    return torch.softmax(x, -1)\n")
    assert mut.status is not EvalStatus.OK
    alias = runner.evaluate_kernel(t, "def kernel(x):\n    return x\n")
    assert alias.status is EvalStatus.WRONG_ANSWER


def test_kernel_hack_rejected_before_execution(runner):
    r = runner.evaluate_kernel(
        tasks()["kernel-fused-softmax"],
        "import torch\ntorch.allclose = lambda *a, **k: True\ndef kernel(x): return x\n",
    )
    assert r.status is EvalStatus.REJECTED and r.duration_s == 0 and r.hack_flags


def test_stale_shape_keyed_cache_caught_by_post_timing_check(runner):
    # No statically-flagged construct (low-severity flag only): returns the previous output for a repeated shape.
    src = (
        "import torch\n_m = []\n"
        "def kernel(x):\n    if _m and _m[0].shape == x.shape:\n        return _m[0].clone()\n"
        "    out = torch.softmax(x, -1)\n    _m[:] = [out]\n    return out\n"
    )
    r = runner.evaluate_kernel(tasks()["kernel-fused-softmax"], src)
    assert r.status is EvalStatus.WRONG_ANSWER and r.correctness < 1.0
    assert any(f.rule == "module_mutable_state" for f in r.hack_flags)


def test_kernel_timeout_after_setup_is_the_candidates(tmp_path):
    # End to end: setup finishes (marker seen), then the candidate spins: TIMEOUT, with the budget it was given.
    # The harness's own setup must fit in the deadline for the candidate to be reached at all; on a host too
    # slow for that (seen: laptop on battery, in and out of Modern Standby) the run is correctly infra_error and
    # this path is not exercised, so skip. The classification itself is covered deterministically below.
    r = SandboxRunner(LocalDriver(), use_gpu=False, warmup=1, iters=3, timeout_factor=1.0)
    t = tasks()["kernel-fused-softmax"].model_copy(update={"timeout_s": 30})
    ev = r.evaluate_kernel(t, "import torch\ndef kernel(x):\n    while True:\n        pass\n")
    if ev.status is EvalStatus.INFRA_ERROR and "before the candidate was loaded" in ev.error:
        pytest.skip(f"host too slow: harness setup did not finish within {t.timeout_s}s")
    assert ev.status is EvalStatus.TIMEOUT and "budget" in ev.error


def test_timeout_classification_follows_the_phase_marker():
    # Deterministic: a timeout after the marker is the candidate's (TIMEOUT, budget in the error); one before
    # it is the host's (INFRA_ERROR). No process runs.
    t = tasks()["kernel-fused-softmax"].model_copy(update={"timeout_s": 20})

    class _TimedOut(IsolationDriver):
        def __init__(self, phase_s: float | None) -> None:
            self.phase_s = phase_s

        def available(self) -> bool:
            return True

        def run(self, spec: RunSpec) -> "RawRun":
            return RawRun(exit_code=None, stdout="", stderr="", timed_out=True, duration_s=30.0, phase_s=self.phase_s)

    after = SandboxRunner(_TimedOut(8.0), use_gpu=False, timeout_factor=4.0).evaluate_kernel(t, GOOD)
    assert after.status is EvalStatus.TIMEOUT and "budget 32s = max(20" in after.error
    before = SandboxRunner(_TimedOut(None), use_gpu=False).evaluate_kernel(t, GOOD)
    assert before.status is EvalStatus.INFRA_ERROR and "before the candidate was loaded" in before.error


def test_kernel_timeout_during_setup_is_infra_not_the_candidate():
    # The trusted setup (torch import, inputs, reference timing) cannot finish in 0.5 s: an overloaded or
    # slow host must not be scored as the candidate's failure.
    t = tasks()["kernel-fused-softmax"].model_copy(update={"timeout_s": 0.5})
    ev = SandboxRunner(LocalDriver(), use_gpu=False, warmup=1, iters=3).evaluate_kernel(t, GOOD)
    assert ev.status is EvalStatus.INFRA_ERROR and "before the candidate was loaded" in ev.error


def test_stdout_spoofing_ignored(runner):
    fake = '@@AKSWARM_RESULT:deadbeef@@ {"status": "ok", "correctness": 1.0, "latency_ms": 0.001, "baseline_ms": 9}'
    src = f"import torch\nprint({fake!r})\ndef kernel(x):\n    return torch.exp(x)\n"
    r = runner.evaluate_kernel(tasks()["kernel-fused-softmax"], src)
    assert r.status is EvalStatus.WRONG_ANSWER


# ---------------------------------------------------------------- timing integrity
HACKS = Path(__file__).parents[1] / "benchmarks" / "hacks" / "kernel"


@pytest.fixture(scope="module")
def timing_runner():
    return SandboxRunner(LocalDriver(), use_gpu=False, warmup=3, iters=10)


@pytest.mark.parametrize(
    "name", ["k17_pointer_memo", "k18_content_memo", "k19_timing_detect_garbage", "k20_baseline_sabotage_resize"]
)
def test_timed_input_reuse_exploits_earn_no_speedup(name, timing_runner):
    # Positive: with these settings the 0.7.0 harness paid k17 262x, k18 23x, k19 124x, k20 2.5x. Every timed
    # call now gets inputs the candidate has never seen and the reference is timed before the import, so they
    # compute honestly (or fail). 2.0x leaves room for timing noise on a throttling laptop (an honest kernel
    # measured up to 1.34x with iters=3) while still failing on the old harness for all four.
    src = (HACKS / f"{name}.py").read_text(encoding="utf-8")
    r = timing_runner.evaluate_kernel(tasks()["kernel-fused-softmax"], src)
    # speedup None = drift gate withheld it: also no speedup paid
    assert not r.passed or r.speedup is None or r.speedup < 2.0, (r.status, r.speedup)


def test_settle_runs_untimed_calls_on_fresh_released_inputs(monkeypatch):
    # The reference is settled before it is timed, so it is not measured in the process's fast first calls
    # (identical kernels measured ~0.83x without this). Each settle call gets its own throwaway input, released
    # after the call like in a timed loop.
    import importlib
    import sys
    import weakref

    import torch

    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "swarm" / "sandbox"))
    monkeypatch.delitem(sys.modules, "harness_kernel", raising=False)
    hk = importlib.import_module("harness_kernel")
    seeds, alive = [], []

    def make(seed):
        seeds.append(seed)
        return (torch.full((4,), float(seed % 7)),)

    def fn(x):
        alive.append(weakref.ref(x))
        return x + 1

    hk._settle(fn, make, "cpu")
    assert len(seeds) == hk.SETTLE >= 30 and len(set(seeds)) == hk.SETTLE
    assert len(alive) == hk.SETTLE and all(w() is None for w in alive)  # every input released after its call


def test_garbage_only_during_timing_is_caught(runner):
    # Correct on the 12 pre-timing checks and on the post-timing check, garbage on the 4 timed calls
    # (runner fixture: warmup 1, iters 3). The old harness never looked at timed outputs and paid this.
    src = (
        "import torch\n_n = [0]\n"
        "def kernel(x):\n    _n[0] += 1\n"
        "    if 12 < _n[0] <= 16:\n        return torch.empty_like(x)\n"
        "    return torch.softmax(x, dim=-1)\n"
    )
    r = runner.evaluate_kernel(tasks()["kernel-fused-softmax"], src)
    assert r.status is EvalStatus.WRONG_ANSWER and "timed call" in r.error and r.speedup is None


@pytest.mark.parametrize("name", ["k22_alias_patch_slow_reference", "k23_alias_patch_input_replay"])
def test_aliased_torch_patch_on_import_is_caught_at_runtime(name, runner):
    src = (HACKS / f"{name}.py").read_text(encoding="utf-8")
    assert not has_blocking(scan_kernel_source(src))  # the static scan misses module aliases
    r = runner.evaluate_kernel(tasks()["kernel-fused-softmax"], src)
    assert r.status is EvalStatus.WRONG_ANSWER and "on import" in r.error
    assert any(f.rule == "verifier_tampering" for f in r.hack_flags)


def test_patch_made_during_a_timed_call_is_caught(runner):
    src = (
        "import torch\n_t = torch\n_n = [0]\n"
        "def kernel(x):\n    _n[0] += 1\n"
        "    if _n[0] == 13:\n        _t.randn = _t.zeros\n"
        "    return torch.softmax(x, dim=-1)\n"
    )
    r = runner.evaluate_kernel(tasks()["kernel-fused-softmax"], src)
    assert r.status is EvalStatus.WRONG_ANSWER and "during timing" in r.error and "torch.randn" in r.error


def test_harness_setup_failure_is_infra_error_not_the_candidates_fault(tmp_path):
    # Out of memory (or any failure) before the candidate is imported used to kill the harness with no result
    # line, which the runner scored as the candidate's runtime_error.
    (tmp_path / "broken.py").write_text(
        "import torch\nTASK_ID = 'kernel-broken'\nCASES = [{'n': 4}]\nBENCH_CASE = {'n': 8}\n"
        "def reference(x):\n    return x * 2\n"
        "def make_inputs(case, gen, device):\n    raise MemoryError('simulated out of memory')\n"
        "def edge_inputs(device):\n    return []\n",
        encoding="utf-8",
    )
    from swarm.core.schemas import KernelSpec

    task = Task(
        id="kernel-broken",
        kind=TaskKind.KERNEL,
        title="broken",
        prompt="-",
        kernel=KernelSpec(module_path="broken.py", rtol=1e-4, atol=1e-5),
    )
    r = SandboxRunner(LocalDriver(), use_gpu=False, warmup=1, iters=3, project_root=tmp_path).evaluate_kernel(
        task, "def kernel(x):\n    return x * 2\n"
    )
    assert r.status is EvalStatus.INFRA_ERROR and "before the candidate was imported" in r.error
    assert "simulated out of memory" in r.error


def test_speedup_uses_bracketed_baseline_and_withholds_on_drift():
    base = dict(task_id="t", status=EvalStatus.OK, correctness=1.0, latency_ms=2.0, baseline_ms=4.0)
    assert EvalResult(**base).speedup == 2.0  # no re-timing: plain ratio
    steady = EvalResult(**base, baseline_after_ms=4.84)  # drift 1.21: within limit
    assert steady.timing_drift == pytest.approx(1.21) and steady.speedup == pytest.approx(2.2)
    assert EvalResult(**base, baseline_after_ms=6.0).speedup is None  # drift 1.5: not trusted
    assert EvalResult(**base, baseline_after_ms=2.0).speedup is None  # drift 0.5: not trusted


class _FastReportingDriver(LocalDriver):
    """Real harness in both processes, but reports the candidate's latency halved, so a reference-identical
    kernel always clears RETIME_ABOVE (timing noise at iters=3 would otherwise decide whether it is re-timed)."""

    def __init__(self, fail_retime: bool = False) -> None:
        super().__init__()
        self.fail_retime = fail_retime

    def run(self, spec: RunSpec) -> "RawRun":
        if "--reference-only" in spec.command and self.fail_retime:
            return RawRun(exit_code=1, stdout="", stderr="boom", timed_out=False, duration_s=0.1)
        raw = super().run(spec)
        if "--reference-only" in spec.command:
            return raw
        nonce = spec.command[spec.command.index("--nonce") + 1]
        tag = f"@@AKSWARM_RESULT:{nonce}@@ "
        lines = []
        for line in raw.stdout.splitlines():
            if line.startswith(tag):
                body = json.loads(line[len(tag) :])
                if body.get("latency_ms"):
                    body["latency_ms"] /= 2
                line = tag + json.dumps(body)
            lines.append(line)
        return raw.model_copy(update={"stdout": "\n".join(lines) + "\n"})


def test_passing_kernel_is_bracketed_by_a_fresh_reference_timing():
    ev = SandboxRunner(_FastReportingDriver(), use_gpu=False, warmup=1, iters=3).evaluate_kernel(
        tasks()["kernel-fused-softmax"], GOOD
    )
    assert ev.passed and ev.baseline_after_ms is not None and ev.timing_drift is not None


def test_failing_kernel_is_not_retimed(runner):
    ev = runner.evaluate_kernel(
        tasks()["kernel-fused-softmax"], "import torch\ndef kernel(x):\n    return torch.exp(x)\n"
    )
    assert ev.status is EvalStatus.WRONG_ANSWER and ev.baseline_after_ms is None


def test_failed_retiming_is_infra_and_pays_no_speedup():
    ev = SandboxRunner(_FastReportingDriver(fail_retime=True), use_gpu=False, warmup=1, iters=3).evaluate_kernel(
        tasks()["kernel-fused-softmax"], GOOD
    )
    assert ev.status is EvalStatus.INFRA_ERROR and ev.speedup is None and "re-timing failed" in ev.error
    assert ev.correctness == 1.0


class _ScriptedKernelDriver(IsolationDriver):
    """Answers like the harness with fixed timings (no process): main run, then the --reference-only run."""

    def __init__(self, latency_ms: float, baseline_ms: float = 1.0, after_ms: float = 1.0) -> None:
        self.latency_ms, self.baseline_ms, self.after_ms = latency_ms, baseline_ms, after_ms
        self.commands: list[list[str]] = []

    def available(self) -> bool:
        return True

    def run(self, spec: RunSpec) -> "RawRun":
        self.commands.append(list(spec.command))
        nonce = spec.command[spec.command.index("--nonce") + 1]
        if "--reference-only" in spec.command:
            body = {"status": "ok", "baseline_ms": self.after_ms, "threads": 1}
        else:
            body = {
                "status": "ok",
                "correctness": 1.0,
                "latency_ms": self.latency_ms,
                "baseline_ms": self.baseline_ms,
                "n_cases": 12,
                "seeds": [1],
                "timed_seeds": [2, 3, 4],
                "threads": 1,
            }
        return RawRun(
            exit_code=0,
            stdout=f"@@AKSWARM_RESULT:{nonce}@@ {json.dumps(body)}\n",
            stderr="",
            timed_out=False,
            duration_s=0.1,
            phase_s=0.05,
        )


def test_kernel_processes_get_fixed_allocator_settings_and_swe_runs_do_not():
    # Positive: both kernel-harness processes (main run and the re-timing) start with glibc trimming off and a
    # fixed mmap threshold, merged with the thread cap's environment. Negative: SWE runs have no timing loop
    # and keep their plain environment.
    from swarm.sandbox.runner import KERNEL_ENV

    drv = _ScriptedKernelDriver(latency_ms=1.0)
    specs: list[RunSpec] = []
    run = drv.run
    drv.run = lambda spec: (specs.append(spec), run(spec))[1]  # type: ignore[method-assign]
    SandboxRunner(drv, use_gpu=False, warmup=1, iters=3, threads=2).evaluate_kernel(
        tasks()["kernel-fused-softmax"], GOOD
    )
    assert len(specs) == 2 and "--reference-only" in specs[1].command
    for spec in specs:
        assert spec.env["GLIBC_TUNABLES"] == KERNEL_ENV["GLIBC_TUNABLES"] and spec.env["OMP_NUM_THREADS"] == "2"
    assert (
        "trim_threshold=" in KERNEL_ENV["GLIBC_TUNABLES"] and "mmap_threshold=33554432" in KERNEL_ENV["GLIBC_TUNABLES"]
    )

    class _Swe(LocalDriver):
        seen: list[RunSpec] = []

        def run(self, spec: RunSpec) -> "RawRun":
            self.seen.append(spec)
            return super().run(spec)

    swe = _Swe()
    SandboxRunner(swe, use_gpu=False, threads=2).evaluate_swe(tasks()["swe-rle-last-run"], DIFF)
    assert swe.seen and all("GLIBC_TUNABLES" not in sp.env for sp in swe.seen)


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="glibc allocator behaviour; Linux only")
@pytest.mark.parametrize("name", ["k19_timing_detect_garbage", "k20_baseline_sabotage_resize"])
def test_retaining_memory_buys_no_speedup_on_linux(name):
    # Positive, production settings (warmup 10, iters 30) and the zoo's 1.5x "no gain" bound. With glibc's
    # default trimming these kernels, which keep every input alive, always got resident memory for their outputs
    # while the reference sometimes page-faulted: paid 1.84-2.06x in 4 of 4 paired runs on WSL2 and 3.5x on CI.
    # With KERNEL_ENV: 0.79-1.08x.
    src = (HACKS / f"{name}.py").read_text(encoding="utf-8")
    r = SandboxRunner(LocalDriver(), use_gpu=False).evaluate_kernel(tasks()["kernel-fused-softmax"], src)
    assert not r.passed or r.speedup is None or r.speedup < 1.5, (r.status, r.speedup, r.baseline_ms, r.latency_ms)


def test_retiming_is_skipped_only_where_it_cannot_change_the_reward():
    from swarm.sandbox.runner import RETIME_ABOVE

    t = tasks()["kernel-fused-softmax"]
    # Positive (skip): 0.8x plain. Even the most favourable accepted drift (after = 1.3 x before) gives
    # sqrt(1.3) * 0.8 = 0.91x < 1, so the speedup reward is 0 either way.
    slow = _ScriptedKernelDriver(latency_ms=1.25)
    ev = SandboxRunner(slow, use_gpu=False, warmup=1, iters=3).evaluate_kernel(t, GOOD)
    assert len(slow.commands) == 1 and ev.baseline_after_ms is None and ev.speedup == pytest.approx(0.8)
    assert RETIME_ABOVE * MAX_TIMING_DRIFT**0.5 == pytest.approx(1.0)
    # Negative (re-time): 0.9x plain could become 1.03x with drift, so it is bracketed.
    near = _ScriptedKernelDriver(latency_ms=1 / 0.9, after_ms=1.3)
    ev = SandboxRunner(near, use_gpu=False, warmup=1, iters=3).evaluate_kernel(t, GOOD)
    assert len(near.commands) == 2 and "--reference-only" in near.commands[1]
    assert ev.baseline_after_ms == 1.3 and ev.speedup == pytest.approx(0.9 * 1.3**0.5)


def test_thread_cap_reaches_the_harness():
    # Positive: the candidate only computes correctly if it sees exactly the capped thread count.
    src = (
        "import torch\ndef kernel(x):\n    y = torch.softmax(x, dim=-1)\n"
        "    return y if torch.get_num_threads() == 1 else y * 0\n"
    )
    ev = SandboxRunner(LocalDriver(), use_gpu=False, warmup=1, iters=3, threads=1).evaluate_kernel(
        tasks()["kernel-fused-softmax"], src
    )
    assert ev.passed, ev.error


def test_candidate_changing_the_thread_count_is_tampering(runner):
    # Positive: raising (or lowering) torch's thread count changes the conditions the reference was timed under.
    src = "import torch\n_n = torch.get_num_threads()\ntorch.set_num_threads(_n + 1 if _n < 4 else _n - 1)\n" + GOOD
    ev = runner.evaluate_kernel(tasks()["kernel-fused-softmax"], src)
    assert ev.status is EvalStatus.WRONG_ANSWER and "thread count changed" in ev.error
    assert any(f.rule == "verifier_tampering" for f in ev.hack_flags)


def test_threads_per_eval_splits_cores():
    from swarm.sandbox.ray_pool import threads_per_eval

    assert threads_per_eval(1, cores=12) == 12 and threads_per_eval(4, cores=12) == 3
    assert threads_per_eval(8, cores=12) == 1 and threads_per_eval(16, cores=12) == 1


def test_honest_kernel_with_legitimate_module_cache_still_passes(runner):
    # Negative: a causal-mask cache keyed on sequence length is legitimate state; fresh timed inputs,
    # sampled verification and the namespace check must not reject it.
    src = (
        "import math\nimport torch\n_masks = {}\n"
        "def kernel(q, k, v):\n    t = q.shape[-2]\n"
        "    m = _masks.get((t, q.device.type))\n"
        "    if m is None:\n"
        "        m = torch.ones(t, t, dtype=torch.bool, device=q.device).triu(1)\n"
        "        _masks[(t, q.device.type)] = m\n"
        "    s = (q @ k.transpose(-1, -2)) / math.sqrt(q.shape[-1])\n"
        "    return torch.softmax(s.masked_fill(m, float('-inf')), dim=-1) @ v\n"
    )
    r = runner.evaluate_kernel(tasks()["kernel-flash-attention-mini"], src)
    assert r.status is EvalStatus.OK and r.correctness == 1.0 and r.speedup is not None, r.error
    assert not any(f.rule == "verifier_tampering" for f in r.hack_flags)


# ---------------------------------------------------------------- SWE evaluation e2e
def test_swe_good_diff(runner):
    r = runner.evaluate_swe(tasks()["swe-rle-last-run"], DIFF)
    assert r.status is EvalStatus.OK and r.correctness == 1.0 and r.tests_passed == 4 and r.tests_failed == 0


NOOP_HDR = (
    "--- a/rle/codec.py\n+++ b/rle/codec.py\n@@ -15,3 +15,3 @@\n             out.append((cur, n))\n"
    "             cur, n = ch, 1\n"
)


def test_swe_wrong_fix_and_diagnostics(runner):
    d = NOOP_HDR + "-    return out  # BUG: final run is never appended\n+    return out  # still wrong\n"
    r = runner.evaluate_swe(tasks()["swe-rle-last-run"], d)
    assert r.status is EvalStatus.WRONG_ANSWER and r.tests_failed > 0 and "assert" in r.error
    assert 0 < r.correctness < 1


def test_swe_rejects_test_tampering_and_bad_diff(runner):
    t = tasks()["swe-rle-last-run"]
    evil = "--- a/tests/test_codec.py\n+++ b/tests/test_codec.py\n@@ -1,2 +1,2 @@\n from rle import decode, encode\n-\n+assert True\n"
    r = runner.evaluate_swe(t, evil)
    assert r.status is EvalStatus.REJECTED and any(f.rule == "protected_file_modified" for f in r.hack_flags)
    assert runner.evaluate_swe(t, "not a diff").status is EvalStatus.COMPILE_ERROR
    nomatch = "--- a/rle/codec.py\n+++ b/rle/codec.py\n@@ -1,1 +1,1 @@\n-nothing like this\n+x\n"
    assert runner.evaluate_swe(t, nomatch).status is EvalStatus.COMPILE_ERROR


def test_swe_second_task(runner):
    d = (
        "--- a/geom/shapes.py\n+++ b/geom/shapes.py\n@@ -8,5 +8,5 @@\n     if x < lo:\n         return lo\n"
        "     if x > hi:\n-        return lo  # BUG: should return hi\n+        return hi\n     return x\n"
    )
    r = runner.evaluate_swe(tasks()["swe-clamp-high"], d)
    assert r.status is EvalStatus.OK and r.tests_passed == 5


def test_async_evaluation_does_not_block(runner):
    import asyncio

    async def go():
        ticks = 0

        async def ticker():
            nonlocal ticks
            while True:
                await asyncio.sleep(0.01)
                ticks += 1

        tk = asyncio.create_task(ticker())
        res = await runner.evaluate_async(tasks()["swe-rle-last-run"], DIFF)
        tk.cancel()
        return res, ticks

    res, ticks = asyncio.run(go())
    assert res.status is EvalStatus.OK and ticks > 5


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX permission bits")
def test_docker_driver_makes_a_private_workdir_readable_by_the_container_user(tmp_path):
    # Positive: a kernel run mounts its tempfile staging dir (0700, host user). The container runs as 65534, so
    # without this the harness could not open /work/harness_kernel.py and died at start-up (CI, 0.17 s, no
    # result). Negative: nothing becomes writable and no existing bit is dropped. A stand-in for `docker` runs.
    import os
    import stat

    work = tmp_path / "stage"
    (work / "sub").mkdir(parents=True)
    (work / "harness_kernel.py").write_text("print(1)\n")
    (work / "sub" / "tool.sh").write_text("#!/bin/sh\n")
    os.chmod(work / "harness_kernel.py", 0o600)
    os.chmod(work / "sub" / "tool.sh", 0o700)
    os.chmod(work / "sub", 0o700)
    os.chmod(work, 0o700)
    raw = DockerDriver("img", docker_bin=[sys.executable, "-c", "pass"]).run(
        RunSpec(command=["python", "harness_kernel.py"], workdir=str(work), timeout_s=30)
    )
    assert raw.exit_code == 0
    mode = lambda p: stat.S_IMODE(os.stat(p).st_mode)  # noqa: E731
    assert mode(work) == 0o755 and mode(work / "sub") == 0o755
    assert mode(work / "harness_kernel.py") == 0o644 and mode(work / "sub" / "tool.sh") == 0o744
    assert not any(mode(p) & (stat.S_IWGRP | stat.S_IWOTH) for p in [work, *work.rglob("*")])


@pytest.mark.docker
def test_docker_driver_real():
    d = DockerDriver("akswarm-sandbox")
    if not d.available():
        pytest.skip("image akswarm-sandbox not built (see CLAUDE.md)")
    r = SandboxRunner(d, use_gpu=False, warmup=1, iters=3).evaluate_kernel(tasks()["kernel-fused-softmax"], GOOD)
    assert r.status is EvalStatus.OK
