"""Glue: score code candidates by running them against tests inside the Docker sandbox."""

from __future__ import annotations

from collections.abc import Callable

from akswarm.sandbox.docker import DockerSandbox
from akswarm.types import ExecutionRequest


def make_code_scorer(sandbox: DockerSandbox, tests: str, timeout_s: float = 10.0) -> Callable[[str], float]:
    """Score 1.0 if `candidate + tests` exits 0 within the timeout, else 0.0."""

    def score(candidate: str) -> float:
        res = sandbox.run(ExecutionRequest(code=candidate + "\n" + tests, timeout_s=timeout_s))
        return 1.0 if res.ok else 0.0

    return score
