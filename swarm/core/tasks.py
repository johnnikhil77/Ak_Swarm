"""Discover benchmark tasks from the `benchmarks/` tree."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

from swarm.core.schemas import KernelSpec, SweSpec, Task, TaskKind

BENCH_ROOT = Path(__file__).resolve().parents[2] / "benchmarks"


def load_kernel_module(path: Path):  # type: ignore[no-untyped-def]
    spec = importlib.util.spec_from_file_location(f"_bench_{path.stem}", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def load_kernel_tasks(root: Path = BENCH_ROOT) -> list[Task]:
    tasks = []
    for p in sorted((root / "kernels").glob("*.py")):
        if p.name.startswith("_"):
            continue
        m = load_kernel_module(p)
        tasks.append(
            Task(
                id=m.TASK_ID,
                kind=TaskKind.KERNEL,
                title=m.TITLE,
                prompt=m.PROMPT,
                kernel=KernelSpec(
                    module_path=str(p.relative_to(root.parent)).replace("\\", "/"), rtol=m.RTOL, atol=m.ATOL
                ),
            )
        )
    return tasks


def load_swe_tasks(root: Path = BENCH_ROOT) -> list[Task]:
    tasks = []
    for meta in sorted((root / "swe").glob("*/task.json")):
        d = json.loads(meta.read_text(encoding="utf-8"))
        tasks.append(
            Task(
                id=d["id"],
                kind=TaskKind.SWE,
                title=d["title"],
                prompt=d["prompt"],
                swe=SweSpec(
                    repo_dir=str(meta.parent.relative_to(root.parent)).replace("\\", "/"),
                    min_tests=d.get("min_tests", 1),
                ),
            )
        )
    return tasks


def load_all_tasks(root: Path = BENCH_ROOT) -> list[Task]:
    return load_kernel_tasks(root) + load_swe_tasks(root)
