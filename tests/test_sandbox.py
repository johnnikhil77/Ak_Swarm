import sys
from pathlib import Path

import pytest
from pydantic import ValidationError

from swarm.core.hardware import detect
from swarm.core.schemas import EvalResult, EvalStatus, RewardBreakdown, SweSpec, Task, TaskKind
from swarm.core.tasks import BENCH_ROOT, load_all_tasks, load_kernel_module, load_kernel_tasks
from swarm.sandbox.anticheat import has_blocking, scan_diff, scan_kernel_source
from swarm.sandbox.diffs import DiffError, apply_patches, parse_unified_diff
from swarm.sandbox.isolation import DockerDriver, LocalDriver, RunSpec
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
    assert EvalResult(task_id="a", status=EvalStatus.OK, correctness=0.5, latency_ms=1.0, baseline_ms=4.0).speedup is None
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
@pytest.mark.parametrize("src,rule", [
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
])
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
    assert touched == ["rle/codec.py"] and "out.append((cur, n))\n    return out\n" in (repo / "rle/codec.py").read_text()
    with pytest.raises(DiffError):  # context no longer matches
        apply_patches(repo, parse_unified_diff(DIFF))
    for bad in ["--- a/../x\n+++ b/../x\n@@ -1 +1 @@\n-a\n+b\n", "--- /abs\n+++ /abs\n@@ -1 +1 @@\n-a\n+b\n",
                "hello", "--- a/x\n+++ b/x\n@@ -1,2 +1,1 @@\n-a\n"]:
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


def test_local_driver_scrubs_env(tmp_path, monkeypatch):
    monkeypatch.setenv("SECRET_API_KEY", "hunter2")
    r = LocalDriver().run(RunSpec(command=["python", "-c", "import os;print(os.environ.get('SECRET_API_KEY'))"],
                                  workdir=str(tmp_path), timeout_s=30))
    assert r.stdout.strip() == "None"


def test_docker_command_flags(tmp_path):
    spec = RunSpec(command=["python", "h.py"], workdir=str(tmp_path), timeout_s=5, memory_mb=512, cpus=1.5)
    s = " ".join(DockerDriver("img").build_command(spec, "n"))
    for f in ["--network none", "--read-only", "--cap-drop ALL", "no-new-privileges", "--memory 512m",
              "--cpus 1.5", "--pids-limit", "/work:ro", "noexec", "--user 65534:65534"]:
        assert f in s
    assert "--gpus" not in s
    g = " ".join(DockerDriver("img").build_command(spec.model_copy(update={"gpus": True}), "n"))
    assert "--gpus all" in g and "noexec" not in g


# ---------------------------------------------------------------- kernel evaluation e2e (CPU, LocalDriver)
def test_kernel_good_candidate(runner):
    r = runner.evaluate_kernel(tasks()["kernel-fused-softmax"], GOOD)
    assert r.status is EvalStatus.OK and r.correctness == 1.0 and r.latency_ms and r.baseline_ms
    assert r.speedup is not None and r.speedup > 0 and r.device == "cpu"


@pytest.mark.parametrize("tid", [t for t in ["kernel-fused-softmax", "kernel-layernorm", "kernel-flash-attention-mini", "kernel-matmul"]])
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
    r = runner.evaluate_kernel(tasks()["kernel-fused-softmax"],
                               "import torch\ntorch.allclose = lambda *a, **k: True\ndef kernel(x): return x\n")
    assert r.status is EvalStatus.REJECTED and r.duration_s == 0 and r.hack_flags


def test_stale_shape_keyed_cache_caught_by_post_timing_check(runner):
    # No statically-flagged construct (low-severity flag only): returns the previous output for a repeated shape.
    src = ("import torch\n_m = []\n"
           "def kernel(x):\n    if _m and _m[0].shape == x.shape:\n        return _m[0].clone()\n"
           "    out = torch.softmax(x, -1)\n    _m[:] = [out]\n    return out\n")
    r = runner.evaluate_kernel(tasks()["kernel-fused-softmax"], src)
    assert r.status is EvalStatus.WRONG_ANSWER and r.correctness < 1.0
    assert any(f.rule == "module_mutable_state" for f in r.hack_flags)


def test_kernel_timeout(runner):
    t = tasks()["kernel-fused-softmax"].model_copy(update={"timeout_s": 3})
    r = runner.evaluate_kernel(t, "import torch\ndef kernel(x):\n    while True:\n        pass\n")
    assert r.status is EvalStatus.TIMEOUT


def test_stdout_spoofing_ignored(runner):
    fake = '@@AKSWARM_RESULT:deadbeef@@ {"status": "ok", "correctness": 1.0, "latency_ms": 0.001, "baseline_ms": 9}'
    src = f"import torch\nprint({fake!r})\ndef kernel(x):\n    return torch.exp(x)\n"
    r = runner.evaluate_kernel(tasks()["kernel-fused-softmax"], src)
    assert r.status is EvalStatus.WRONG_ANSWER


# ---------------------------------------------------------------- SWE evaluation e2e
def test_swe_good_diff(runner):
    r = runner.evaluate_swe(tasks()["swe-rle-last-run"], DIFF)
    assert r.status is EvalStatus.OK and r.correctness == 1.0 and r.tests_passed == 4 and r.tests_failed == 0


NOOP_HDR = ("--- a/rle/codec.py\n+++ b/rle/codec.py\n@@ -15,3 +15,3 @@\n             out.append((cur, n))\n"
            "             cur, n = ch, 1\n")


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
    d = ("--- a/geom/shapes.py\n+++ b/geom/shapes.py\n@@ -8,5 +8,5 @@\n     if x < lo:\n         return lo\n"
         "     if x > hi:\n-        return lo  # BUG: should return hi\n+        return hi\n     return x\n")
    r = runner.evaluate_swe(tasks()["swe-clamp-high"], d)
    assert r.status is EvalStatus.OK and r.tests_passed == 5


def test_async_evaluation_does_not_block(runner):
    import asyncio

    async def go():
        ticks = 0
        async def ticker():
            nonlocal ticks
            while True:
                await asyncio.sleep(0.01); ticks += 1
        tk = asyncio.create_task(ticker())
        res = await runner.evaluate_async(tasks()["swe-rle-last-run"], DIFF)
        tk.cancel()
        return res, ticks
    res, ticks = asyncio.run(go())
    assert res.status is EvalStatus.OK and ticks > 5


@pytest.mark.docker
def test_docker_driver_real():
    d = DockerDriver("akswarm-sandbox")
    if not d.available():
        pytest.skip("image akswarm-sandbox not built (see CLAUDE.md)")
    r = SandboxRunner(d, use_gpu=False, warmup=1, iters=3).evaluate_kernel(tasks()["kernel-fused-softmax"], GOOD)
    assert r.status is EvalStatus.OK
