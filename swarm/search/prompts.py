"""Prompt construction: task + trajectory of (attempt, diagnostic feedback) pairs."""

from __future__ import annotations

from swarm.core.schemas import Task, TaskKind
from swarm.search.client import ChatMessage
from swarm.search.diagnostics import Diagnostic

SYSTEM_KERNEL = (
    "You are an expert GPU/CPU kernel engineer. Reason step by step inside <think>...</think>, then output "
    "EXACTLY ONE ```python code block containing a complete module that defines `kernel(...)` (Triton kernels "
    "are Python too). Allowed imports: torch, triton, math, typing. Do not import os/sys/"
    "subprocess/io, do not read files, do not modify torch or any module, do not cache outputs, do not mutate "
    "inputs. Correctness is verified on random and edge-case inputs, then speed is measured."
)
SYSTEM_SWE = (
    "You are an expert software engineer fixing a bug. Reason step by step inside <think>...</think>, then output "
    "EXACTLY ONE ```diff block containing a unified diff (with --- a/path, +++ b/path, accurate @@ hunks) against "
    "the repository. Never modify tests, conftest, or config files; do not skip tests or exit early."
)


def _context(task: Task) -> str:
    if task.kind is TaskKind.SWE and task.swe is not None:
        from swarm.core.tasks import BENCH_ROOT

        root = BENCH_ROOT.parent / task.swe.repo_dir
        files = []
        for p in sorted(root.rglob("*.py")):
            rel = p.relative_to(root).as_posix()
            if "__pycache__" not in rel:
                files.append(f"### {rel}\n```python\n{p.read_text(encoding='utf-8')}```")
        return "\n\nRepository files:\n" + "\n".join(files)
    return ""


def build_messages(task: Task, history: list[tuple[str, Diagnostic]], history_limit: int = 3) -> list[ChatMessage]:
    """`history` is the ancestor path (raw completion, feedback), oldest first."""
    sys_prompt = SYSTEM_KERNEL if task.kind is TaskKind.KERNEL else SYSTEM_SWE
    msgs = [
        ChatMessage(role="system", content=sys_prompt),
        ChatMessage(role="user", content=f"Task: {task.title}\n\n{task.prompt}{_context(task)}"),
    ]
    for completion, diag in history[-history_limit:] if history_limit else []:
        msgs.append(ChatMessage(role="assistant", content=completion))
        msgs.append(
            ChatMessage(
                role="user",
                content="Evaluation feedback for your previous attempt:\n"
                + diag.render()
                + "\nImprove it and answer in the same format.",
            )
        )
    return msgs
