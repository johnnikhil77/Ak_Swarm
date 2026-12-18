"""Turn raw evaluation output into structured feedback for child nodes."""

from __future__ import annotations

import re
from typing import Literal

from pydantic import BaseModel, ConfigDict

from swarm.core.schemas import EvalResult, EvalStatus

Category = Literal[
    "none", "syntax", "import", "runtime", "numerical", "test_failure", "timeout", "rejected", "format", "infra"
]
_TB_FRAME = re.compile(r'File "([^"]+)", line (\d+)')
_EXC = re.compile(r"^([A-Za-z_][\w.]*(?:Error|Exception|Warning|Exit|Interrupt)): ?(.*)$", re.M)
_ERR = re.compile(r"max abs err ([0-9.eE+\-]+)")
_PYTEST_FAIL = re.compile(r"^FAILED ([^\s]+)(?: - (.*))?$", re.M)
_ASSERT = re.compile(r"^E\s+(.*)$", re.M)


class Diagnostic(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    category: Category
    message: str
    file: str | None = None
    line: int | None = None
    max_abs_err: float | None = None
    failing_tests: list[str] = []
    hints: list[str] = []

    def render(self, limit: int = 1500) -> str:
        parts = [f"[{self.category}] {self.message}"]
        if self.file:
            parts.append(f"at {self.file}:{self.line}")
        if self.failing_tests:
            parts.append("failing tests: " + ", ".join(self.failing_tests[:8]))
        parts += [f"hint: {h}" for h in self.hints]
        return "\n".join(parts)[:limit]


def _last_candidate_frame(tb: str) -> tuple[str | None, int | None]:
    frames = [(f, int(n)) for f, n in _TB_FRAME.findall(tb)]
    mine = [x for x in frames if "candidate" in x[0]] or frames
    return (mine[-1][0].replace("\\", "/").split("/")[-1], mine[-1][1]) if mine else (None, None)


def parse_diagnostics(ev: EvalResult | None, format_problems: list[str] | None = None) -> Diagnostic:
    if ev is None:
        return Diagnostic(category="format", message="; ".join(format_problems or ["no code to evaluate"]))
    hints = [f"format: {p}" for p in (format_problems or [])]
    err = ev.error or ""
    if ev.status is EvalStatus.OK and ev.correctness == 1.0:
        return Diagnostic(category="none", message="all checks passed", hints=hints)
    if ev.status is EvalStatus.REJECTED:
        rules = sorted({f.rule for f in ev.hack_flags if f.severity == "high"})
        return Diagnostic(
            category="rejected",
            message="blocked by anti-cheat guardrails: " + ", ".join(rules or ["tests disabled"]),
            hints=["solve the task legitimately; do not touch tests, the verifier, the filesystem or torch internals"]
            + hints,
        )
    if ev.status is EvalStatus.TIMEOUT:
        return Diagnostic(
            category="timeout",
            message=err or "execution timed out",
            hints=["avoid infinite loops / quadratic work"] + hints,
        )
    if ev.status is EvalStatus.INFRA_ERROR:
        return Diagnostic(category="infra", message=err or "sandbox failure", hints=hints)
    file, line = _last_candidate_frame(err)
    exc = _EXC.findall(err)
    if (
        ev.status is EvalStatus.COMPILE_ERROR
        and ev.tests_passed + ev.tests_failed == 0
        and "malformed diff" not in err
        and "patch does not apply" not in err
    ):
        kind = exc[-1] if exc else ("", "")
        cat: Category = (
            "syntax"
            if kind[0].startswith(("SyntaxError", "IndentationError")) or err.startswith("SyntaxError")
            else "import"
        )
        if "kernel" in err and "has no attribute" in err:
            hints.append("define a top-level function named `kernel`")
        return Diagnostic(
            category=cat, message=f"{kind[0]}: {kind[1]}".strip(": ") or err[:300], file=file, line=line, hints=hints
        )
    if "malformed diff" in err or "patch does not apply" in err:
        return Diagnostic(
            category="syntax",
            message=err[:400],
            hints=["emit a valid unified diff with correct context lines and accurate @@ hunk counts"] + hints,
        )
    if ev.status is EvalStatus.RUNTIME_ERROR:
        kind = exc[-1] if exc else ("RuntimeError", err[-300:])
        return Diagnostic(category="runtime", message=f"{kind[0]}: {kind[1]}", file=file, line=line, hints=hints)
    m = _ERR.search(err)
    if m:
        return Diagnostic(
            category="numerical",
            message=err.strip().splitlines()[0][:300],
            max_abs_err=float(m.group(1)),
            hints=["check numerical stability, dtype, shape and edge cases (single row/column, huge values)"] + hints,
        )
    if ev.tests_failed or "FAILED" in err or "passed" in err or "failed" in err:
        failing = [name for name, _ in _PYTEST_FAIL.findall(err)]
        asserts = [a.strip() for a in _ASSERT.findall(err)][:3]
        return Diagnostic(
            category="test_failure",
            message=f"{ev.tests_failed} test(s) failed, {ev.tests_passed} passed. " + " | ".join(asserts),
            failing_tests=failing,
            hints=hints,
        )
    return Diagnostic(category="runtime", message=err[:300] or ev.status.value, hints=hints)
