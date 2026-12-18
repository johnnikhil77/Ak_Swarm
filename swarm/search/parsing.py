"""Parse `<think>...</think>` + fenced code / unified diff from model completions."""

from __future__ import annotations

import re

from pydantic import BaseModel, ConfigDict

from swarm.core.schemas import TaskKind

_THINK = re.compile(r"<think>(.*?)</think>", re.S)
_FENCE = re.compile(r"```[ \t]*([A-Za-z0-9_+\-]*)[ \t]*\n(.*?)```", re.S)
_KERNEL_LANGS = frozenset({"python", "py", "triton", ""})
_DIFF_LANGS = frozenset({"diff", "patch", ""})


class ParsedCompletion(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    think: str = ""
    code: str = ""
    format_ok: bool = False  # strict: one closed <think> block first, then exactly the expected artifact
    problems: list[str] = []


def parse_completion(text: str, kind: TaskKind) -> ParsedCompletion:
    """Lenient extraction (use the last matching fenced block) with a strict `format_ok` flag."""
    problems: list[str] = []
    m = _THINK.search(text)
    think = m.group(1).strip() if m else ""
    if "<think>" in text and m is None:
        problems.append("unclosed <think> block")
    elif m is None:
        problems.append("missing <think> block")
    elif text[: m.start()].strip():
        problems.append("text before <think> block")
    if len(_THINK.findall(text)) > 1:
        problems.append("multiple <think> blocks")
    answer = text[m.end() :] if m else (text.split("<think>")[0] if "<think>" in text else text)
    fences = _FENCE.findall(answer)
    allowed = _KERNEL_LANGS if kind is TaskKind.KERNEL else _DIFF_LANGS
    code = ""
    matching = [body for lang, body in fences if lang.lower() in allowed]
    if matching:
        code = matching[-1].strip("\n") + "\n"
    elif kind is TaskKind.SWE and re.search(r"^--- .+\n\+\+\+ .+\n@@ ", answer, re.M):
        code = answer[re.search(r"^--- ", answer, re.M).start() :].strip("\n") + "\n"  # type: ignore[union-attr]
        problems.append("diff not in a ```diff fence")
    else:
        langs = sorted({lang or "(none)" for lang, _ in fences})
        if kind is TaskKind.KERNEL and "cuda" in {lang.lower() for lang, _ in fences}:
            problems.append("CUDA C++ blocks are not supported by the harness; use a ```python or ```triton block")
        else:
            problems.append(
                f"no {'python/triton' if kind is TaskKind.KERNEL else 'diff'} code block found (fences: {langs})"
            )
    if len(matching) > 1:
        problems.append("multiple code blocks (last one used)")
    return ParsedCompletion(think=think, code=code, format_ok=bool(code) and not problems, problems=problems)
