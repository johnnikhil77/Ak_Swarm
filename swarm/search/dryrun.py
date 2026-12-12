"""Offline dry-run policy: a ScriptedClient that replays known-good/known-bad candidates.

It performs NO model inference. Its purpose is to exercise the full pipeline (prompt -> parse -> sandbox ->
reward -> search -> telemetry) without an LLM server. Results say nothing about model capability."""

from __future__ import annotations

from swarm.core.schemas import Task, TaskKind
from swarm.core.tasks import BENCH_ROOT, load_kernel_module
from swarm.search.client import ChatMessage, ScriptedClient

WRONG_KERNEL = "import torch\n\ndef kernel(*args):\n    return args[0].clone()\n"


def _wrap(body: str, fence: str) -> str:
    return f"<think>dry-run scripted candidate</think>\n```{fence}\n{body}```"


def dry_run_client(task: Task) -> ScriptedClient:
    if task.kind is TaskKind.KERNEL and task.kernel:
        starter = load_kernel_module(BENCH_ROOT.parent / task.kernel.module_path).STARTER_SOURCE.strip("\n") + "\n"
        wrong = WRONG_KERNEL

        def fn(messages: list[ChatMessage], n: int) -> list[str]:
            fed_back = any("Evaluation feedback" in m.content for m in messages)
            out = []
            for i in range(n):
                if not fed_back and i == 0:
                    out.append(_wrap(wrong, "python"))
                else:
                    out.append(_wrap(starter + f"# scripted variant {len(messages)}-{i}\n", "python"))
            return out

        return ScriptedClient(fn)
    assert task.swe is not None
    fix = (BENCH_ROOT.parent / task.swe.repo_dir / "reference_fix.diff").read_text(encoding="utf-8")
    return ScriptedClient(lambda messages, n: [_wrap(fix, "diff")] * n)
