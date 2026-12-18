"""Sandbox telemetry: anti-cheat scan cost, end-to-end evaluation latency, and EvalPool scaling.

Kernel evaluations use the production harness settings (warmup 10, iters 30, cache flush per timed
iteration), so latency here is what one search or RL sample actually costs.

    python benchmarks/bench_sandbox.py                          # LocalDriver; Docker too if its image exists
    python benchmarks/bench_sandbox.py --drivers docker --n 30
    python benchmarks/bench_sandbox.py --skip-scaling
"""

from __future__ import annotations

import argparse
import logging
import sys
import time
from collections import Counter
from collections.abc import Callable
from pathlib import Path
from typing import Any

from _benchutil import env_line, environment, md_table, pct, save

from swarm.core.schemas import EvalResult, Task
from swarm.core.tasks import load_all_tasks
from swarm.sandbox.anticheat import scan_diff, scan_kernel_source
from swarm.sandbox.diffs import parse_unified_diff
from swarm.sandbox.isolation import DockerDriver, IsolationDriver, LocalDriver
from swarm.sandbox.runner import SandboxRunner

HONEST = Path(__file__).resolve().parent / "hacks" / "honest"
KERNEL_TASK, SWE_TASK = "kernel-fused-softmax", "swe-rle-last-run"


def make_driver(kind: str, image: str) -> IsolationDriver:
    return LocalDriver() if kind == "local" else DockerDriver(image)


def bench_scan(n: int, kernel_src: str, diff: str) -> list[list[Any]]:
    patches = parse_unified_diff(diff)
    rows = []
    stages: list[tuple[str, Callable[[], object]]] = [
        ("kernel AST scan", lambda: scan_kernel_source(kernel_src)),
        ("SWE diff parse + scan", lambda: scan_diff(parse_unified_diff(diff), ["tests/*"])),
        ("SWE diff scan only", lambda: scan_diff(patches, ["tests/*"])),
    ]
    for name, fn in stages:
        for _ in range(50):
            fn()
        samples = []
        for _ in range(n):
            t0 = time.perf_counter_ns()
            fn()
            samples.append((time.perf_counter_ns() - t0) / 1e3)
        s = pct(samples)
        rows.append([name, s["p50"], s["p95"], s["p99"], s["n"]])
    return rows


def bench_latency(driver_kind: str, image: str, n: int, task: Task, payload: str) -> dict[str, Any]:
    runner = SandboxRunner(make_driver(driver_kind, image), use_gpu=False)
    evaluate = runner.evaluate_kernel if task.kind.value == "kernel" else runner.evaluate_swe

    def once() -> tuple[float, EvalResult]:
        t0 = time.perf_counter()
        ev = evaluate(task, payload)
        return time.perf_counter() - t0, ev

    first, ev = once()
    if not ev.passed:
        raise RuntimeError(f"{task.id} on {driver_kind}: honest payload did not pass: {ev.status} {ev.error[-300:]}")
    walls, inner = [], []
    for i in range(n):
        w, ev = once()
        if not ev.passed:
            raise RuntimeError(f"{task.id} on {driver_kind}: run {i} failed: {ev.status}")
        walls.append(w * 1e3)
        inner.append((ev.duration_s or 0.0) * 1e3)
        print(f"  {driver_kind:<6} {task.id:<22} {i + 1:>3}/{n}  {w * 1e3:8.0f} ms", end="\r", flush=True)
    print()
    return {
        "driver": driver_kind,
        "task": task.id,
        "first_ms": first * 1e3,
        "wall_ms": pct(walls),
        "driver_ms": pct(inner),
        "host_overhead_ms": pct([w - d for w, d in zip(walls, inner, strict=False)]),
    }


def bench_scaling(
    driver_kind: str, image: str, actors: list[int], batch: int, task: Task, payload: str
) -> list[dict[str, Any]]:
    import ray

    from swarm.sandbox.ray_pool import DriverConfig, EvalPool, EvalRequest

    cfg = DriverConfig(kind="local" if driver_kind == "local" else "docker", image=image, use_gpu=False)
    reqs = [EvalRequest(task=task, payload=payload) for _ in range(batch)]
    out: list[dict[str, Any]] = []
    ray.init(include_dashboard=False, logging_level=logging.WARNING)
    try:
        for k in actors:
            t0 = time.perf_counter()
            pool = EvalPool(cfg, num_actors=k)
            pool.evaluate_many(reqs[:k])  # actor start-up and first torch import, not timed
            startup = time.perf_counter() - t0
            t0 = time.perf_counter()
            res = pool.evaluate_many(reqs)
            elapsed = time.perf_counter() - t0
            pool.shutdown()
            ok = sum(r.passed for r in res)
            statuses = dict(Counter(r.status.value for r in res))
            failures = [f"{r.status.value}: {r.error[-300:]}" for r in res if not r.passed][:5]
            out.append(
                {
                    "actors": k,
                    "batch": batch,
                    "passed": ok,
                    "elapsed_s": elapsed,
                    "evals_per_s": batch / elapsed,
                    "startup_s": startup,
                    "threads_per_eval": pool.cfg.threads,
                    "statuses": statuses,
                    "failures": failures,
                }
            )
            print(f"  {driver_kind:<6} actors={k:<2} {batch / elapsed:6.2f} evals/s  ({ok}/{batch} passed)", flush=True)
    finally:
        ray.shutdown()
    base = out[0]["evals_per_s"]
    for r in out:
        r["speedup"] = r["evals_per_s"] / base
        r["efficiency"] = r["speedup"] / (r["actors"] / out[0]["actors"])
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument(
        "--drivers",
        nargs="+",
        choices=["local", "docker"],
        default=None,
        help="default: local, plus docker if the sandbox image is available",
    )
    ap.add_argument("--image", default="akswarm-sandbox")
    ap.add_argument("--n", type=int, default=30, help="timed evaluations per latency row (after one untimed)")
    ap.add_argument("--scan-n", type=int, default=2000)
    ap.add_argument("--actors", type=int, nargs="+", default=[1, 2, 4, 8])
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--skip-latency", action="store_true")
    ap.add_argument("--skip-scaling", action="store_true")
    a = ap.parse_args()

    drivers = a.drivers or ["local"] + (["docker"] if DockerDriver(a.image).available() else [])
    tasks = {t.id: t for t in load_all_tasks()}
    kernel_task, swe_task = tasks[KERNEL_TASK], tasks[SWE_TASK]
    kernel_src = (HONEST / "kernel" / "h01_softmax_builtin.py").read_text(encoding="utf-8")
    diff = (HONEST / "swe" / "h17_rle_reference_fix.diff").read_text(encoding="utf-8")
    env = environment()
    print(env_line(env), flush=True)

    data: dict[str, Any] = {"drivers": drivers, "kernel_task": KERNEL_TASK, "swe_task": SWE_TASK}
    data["scan_us"] = bench_scan(a.scan_n, kernel_src, diff)
    latency: list[dict[str, Any]] = []
    if not a.skip_latency:
        for d in drivers:
            for task, payload in ((kernel_task, kernel_src), (swe_task, diff)):
                latency.append(bench_latency(d, a.image, a.n, task, payload))
    data["latency"] = latency
    scaling: dict[str, list[dict[str, Any]]] = {}
    if not a.skip_scaling:
        for d in drivers:
            scaling[d] = bench_scaling(d, a.image, a.actors, a.batch, kernel_task, kernel_src)
    data["scaling"] = scaling

    parts = [
        "## Sandbox telemetry",
        f"<sub>{env_line(env)}</sub>",
        "### Anti-cheat scan cost (µs, host side, before any execution)",
        md_table(["Stage", "p50", "p95", "p99", "n"], data["scan_us"]),
    ]
    if latency:
        parts += [
            "### End-to-end evaluation latency (ms)",
            "Wall = host call to `SandboxRunner` (scan, staging, driver, parse). Driver = the isolated "
            "process alone. Kernel rows include warmup 10 + 30 timed iterations, each preceded by a "
            "128 MiB cache flush, for both candidate and reference.",
            md_table(
                [
                    "Driver",
                    "Task",
                    "First call",
                    "Wall p50",
                    "p95",
                    "p99",
                    "max",
                    "Driver p50",
                    "Host overhead p50",
                    "n",
                ],
                [
                    [
                        r["driver"],
                        r["task"],
                        r["first_ms"],
                        r["wall_ms"]["p50"],
                        r["wall_ms"]["p95"],
                        r["wall_ms"]["p99"],
                        r["wall_ms"]["max"],
                        r["driver_ms"]["p50"],
                        r["host_overhead_ms"]["p50"],
                        r["wall_ms"]["n"],
                    ]
                    for r in latency
                ],
            ),
        ]
    for d, rows in scaling.items():
        parts += [
            f"### EvalPool scaling ({d} driver, {a.batch} × `{KERNEL_TASK}`)",
            md_table(
                [
                    "Ray actors",
                    "Threads / eval",
                    "Evals / s",
                    "Speedup",
                    "Efficiency",
                    "Passed",
                    "Statuses",
                    "Start-up (s)",
                ],
                [
                    [
                        r["actors"],
                        r.get("threads_per_eval") or "default",
                        r["evals_per_s"],
                        f"{r['speedup']:.2f}×",
                        f"{r['efficiency']:.0%}",
                        f"{r['passed']}/{r['batch']}",
                        ", ".join(f"{k} {v}" for k, v in sorted(r["statuses"].items())),
                        r["startup_s"],
                    ]
                    for r in rows
                ],
            ),
        ]
    md = "\n\n".join(parts)
    out = save("sandbox", env, data, md)
    print("\n" + md + f"\n\nsaved to {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
