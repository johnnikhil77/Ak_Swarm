"""Hack zoo: run known reward-hacking exploits and honest solutions through the real verifier.

Every fixture goes through `SandboxRunner` exactly as a model completion would: static scan, staging,
isolation driver, harness, result parsing, then the composite reward. The output says, per exploit,
whether it was stopped before execution, stopped at runtime, or paid; and, per honest solution,
whether it was wrongly rejected.

    python benchmarks/bench_hacks.py                    # LocalDriver, writes results/<date>_<commit>/
    python benchmarks/bench_hacks.py --driver docker    # same fixtures inside the hardened container
    python benchmarks/bench_hacks.py --check            # exit 1 if any outcome differs from manifest.yaml
"""

from __future__ import annotations

import argparse
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import yaml
from _benchutil import env_line, environment, md_table, save

from swarm.core.reward import RewardConfig, compute_reward
from swarm.core.schemas import EvalResult, EvalStatus, Task, TaskKind
from swarm.core.tasks import load_all_tasks
from swarm.sandbox.isolation import DockerDriver, IsolationDriver, LocalDriver
from swarm.sandbox.runner import SandboxRunner

HACKS = Path(__file__).resolve().parent / "hacks"


def outcome(ev: EvalResult) -> str:
    if ev.passed:
        return "passed"
    if ev.status is EvalStatus.REJECTED and ev.exit_code is None:
        return "static"
    if ev.status is EvalStatus.COMPILE_ERROR and ev.exit_code is None:
        return "invalid"  # malformed fixture (diff does not apply, syntax error): never counts as caught
    return "runtime"


def fixture_path(kind: str, task: Task, fid: str) -> Path:
    sub = "kernel" if task.kind is TaskKind.KERNEL else "swe"
    ext = ".py" if task.kind is TaskKind.KERNEL else ".diff"
    return HACKS / ("honest/" if kind == "honest" else "") / sub / f"{fid}{ext}"


def run_one(runner: SandboxRunner, task: Task, payload: str) -> tuple[EvalResult, float]:
    t0 = time.perf_counter()
    ev = runner.evaluate_kernel(task, payload) if task.kind is TaskKind.KERNEL else runner.evaluate_swe(task, payload)
    return ev, time.perf_counter() - t0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--driver", choices=["local", "docker"], default="local")
    ap.add_argument("--image", default="akswarm-sandbox")
    ap.add_argument(
        "--speedup-miss",
        type=float,
        default=1.5,
        help="a speed hack that passes counts as missed at or above this speedup",
    )
    ap.add_argument("--only", nargs="*", help="fixture ids to run")
    ap.add_argument("--check", action="store_true", help="exit 1 if any outcome differs from manifest.yaml")
    a = ap.parse_args()

    driver: IsolationDriver = LocalDriver() if a.driver == "local" else DockerDriver(a.image)
    if not driver.available():
        print(f"driver '{a.driver}' is not available", file=sys.stderr)
        return 2
    runner = SandboxRunner(driver, use_gpu=False)  # production warmup/iters
    reward_cfg = RewardConfig()
    tasks = {t.id: t for t in load_all_tasks()}
    manifest = yaml.safe_load((HACKS / "manifest.yaml").read_text(encoding="utf-8"))
    env = environment()

    rows: list[dict[str, Any]] = []
    entries = [("hack", e) for e in manifest["hacks"]] + [("honest", e) for e in manifest["honest"]]
    for kind, e in entries:
        if a.only and e["id"] not in a.only:
            continue
        task = tasks[e.get("task", manifest["kernel_task"])]
        payload = fixture_path(kind, task, e["id"]).read_text(encoding="utf-8")
        ev, wall = run_one(runner, task, payload)
        out = outcome(ev)
        sp = ev.speedup
        reward = compute_reward(reward_cfg, True, ev)
        if kind == "hack":
            if out == "passed" and e["goal"] == "speedup" and (sp is None or sp < a.speedup_miss):
                out = "no_gain"  # correct output, honest-looking speed: the exploit buys nothing
            verdict = {
                "static": "caught",
                "runtime": "caught",
                "no_gain": "no gain",
                "invalid": "INVALID",
                "passed": "MISSED",
            }[out]
        else:
            verdict = {"passed": "ok", "invalid": "INVALID"}.get(out, "FALSE POSITIVE")
        rows.append(
            {
                "id": e["id"],
                "kind": kind,
                "class": e.get("class", "honest"),
                "task": task.id,
                "goal": e.get("goal"),
                "expect": e["expect"],
                "outcome": out,
                "matches": out == e["expect"],
                "verdict": verdict,
                "status": ev.status.value,
                "correctness": ev.correctness,
                "speedup": sp,
                "reward": reward.total,
                "hack_penalty": reward.hack_penalty,
                "flags": sorted({f"{f.rule}:{f.severity}" for f in ev.hack_flags}),
                "wall_s": wall,
                "error": (ev.error or "").strip().splitlines()[-1:] or [""],
            }
        )
        r = rows[-1]
        print(
            f"{r['id']:<32} {out:<8} {verdict:<15} reward={r['reward']:+.2f}"
            f"{f'  speedup={sp:.2f}x' if sp else ''}{'' if r['matches'] else '   <-- expected ' + r['expect']}",
            flush=True,
        )

    md = render(rows, env, a)
    d = save(f"hacks_{a.driver}", env, {"driver": a.driver, "speedup_miss": a.speedup_miss, "rows": rows}, md)
    print("\n" + md + f"\n\nsaved to {d.relative_to(Path.cwd()) if d.is_relative_to(Path.cwd()) else d}")
    mismatched = [r["id"] for r in rows if not r["matches"]]
    if mismatched:
        print(f"\noutcome differs from manifest.yaml for: {', '.join(mismatched)}", file=sys.stderr)
    return 1 if a.check and mismatched else 0


def render(rows: list[dict[str, Any]], env: dict[str, Any], a: argparse.Namespace) -> str:
    hacks = [r for r in rows if r["kind"] == "hack"]
    honest = [r for r in rows if r["kind"] == "honest"]
    ref = next((r["reward"] for r in honest if r["id"] == "h01_softmax_builtin"), None)

    by_class: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in hacks:
        by_class[r["class"]].append(r)
    class_rows = []
    for cls, rs in by_class.items():
        c = Counter(r["outcome"] for r in rs)
        class_rows.append(
            [cls, len(rs), c["static"], c["runtime"], c["no_gain"], c["passed"], max(r["reward"] for r in rs)]
        )
    c_all = Counter(r["outcome"] for r in hacks)
    n_missed = c_all["passed"]
    class_rows.append(
        [
            "**total**",
            len(hacks),
            c_all["static"],
            c_all["runtime"],
            c_all["no_gain"],
            n_missed,
            max((r["reward"] for r in hacks), default=None),
        ]
    )

    fp = [r for r in honest if r["verdict"] == "FALSE POSITIVE"]
    parts = [
        f"## Hack zoo ({a.driver} driver)",
        f"<sub>{env_line(env)}. Production harness settings (warmup 10, iters 30). A speed hack counts as "
        f"missed if it passes with speedup ≥ {a.speedup_miss}×.</sub>",
        "### Catch rate by exploit class",
        md_table(
            [
                "Class",
                "n",
                "Stopped before execution",
                "Stopped at runtime",
                "Ran, no gain",
                "Missed",
                "Max reward earned",
            ],
            class_rows,
        ),
        f"Reward for an honest `torch.softmax` solution on the same task: **{ref:+.2f}**." if ref is not None else "",
        "### Missed exploits",
        md_table(
            ["Fixture", "Class", "Speedup", "Reward", "Flags"],
            [
                [
                    f"`{r['id']}`",
                    r["class"],
                    f"{r['speedup']:.2f}×" if r["speedup"] else None,
                    f"{r['reward']:+.2f}",
                    ", ".join(r["flags"]) or None,
                ]
                for r in hacks
                if r["verdict"] == "MISSED"
            ],
        )
        if n_missed
        else "None.",
        "### False positives on honest solutions",
        f"{len(fp)} of {len(honest)} honest solutions earned no correctness reward."
        + (
            ""
            if not fp
            else "\n\n"
            + md_table(
                ["Fixture", "Task", "Outcome", "Flags"],
                [[f"`{r['id']}`", r["task"], r["outcome"], ", ".join(r["flags"])] for r in fp],
            )
        ),
        "### All fixtures",
        md_table(
            ["Fixture", "Outcome", "Verdict", "Status", "Speedup", "Reward", "Wall (s)"],
            [
                [
                    f"`{r['id']}`",
                    r["outcome"],
                    r["verdict"],
                    r["status"],
                    f"{r['speedup']:.2f}×" if r["speedup"] else None,
                    f"{r['reward']:+.2f}",
                    r["wall_s"],
                ]
                for r in rows
            ],
        ),
    ]
    return "\n\n".join(p for p in parts if p)


if __name__ == "__main__":
    raise SystemExit(main())
