"""Shared search plumbing: tree nodes, budgets, and the propose->parse->evaluate->reward expander."""

from __future__ import annotations

import hashlib
import logging
import math
import time
from collections.abc import Callable
from dataclasses import dataclass, field

from pydantic import BaseModel, ConfigDict

from swarm.core.reward import RewardConfig, compute_reward, normalize
from swarm.core.schemas import Attempt, EvalResult, EvalStatus, Node, Task, TaskKind
from swarm.search.client import Completion, LLMClient
from swarm.search.config import BudgetConfig
from swarm.search.diagnostics import Diagnostic, parse_diagnostics
from swarm.search.evaluators import Evaluator
from swarm.search.parsing import parse_completion
from swarm.search.prompts import build_messages

log = logging.getLogger("swarm.search")


class TreeNode:
    __slots__ = (
        "id",
        "parent",
        "depth",
        "attempt",
        "diag",
        "prior",
        "value",
        "visits",
        "value_sum",
        "children",
        "terminal",
    )

    def __init__(
        self,
        id: str,
        parent: TreeNode | None,
        attempt: Attempt | None,
        diag: Diagnostic | None,
        prior: float = 1.0,
        value: float = 0.0,
    ) -> None:
        self.id, self.parent, self.attempt, self.diag = id, parent, attempt, diag
        self.depth: int = 0 if parent is None else parent.depth + 1
        self.prior, self.value = prior, value  # value: this attempt's own normalised reward
        self.visits, self.value_sum = 0, 0.0
        self.children: list[TreeNode] = []
        self.terminal = False

    @property
    def q(self) -> float:
        return self.value_sum / self.visits if self.visits else 0.0

    def path(self) -> list[TreeNode]:
        out, n = [], self
        while n.parent is not None:
            out.append(n)
            n = n.parent
        return out[::-1]

    def to_schema(self) -> Node:
        return Node(
            id=self.id,
            parent_id=self.parent.id if self.parent else None,
            depth=self.depth,
            attempt=self.attempt,
            prior=self.prior,
            visits=self.visits,
            value_sum=self.value_sum,
            children=[c.id for c in self.children],
        )


class SearchPoint(BaseModel):
    """One sample of the compute-vs-quality curve (Pass@k scaling input for the dashboard)."""

    model_config = ConfigDict(frozen=True)
    evals: int
    tokens: int
    seconds: float
    best_reward: float
    passed: bool
    best_speedup: float | None


class SearchResult(BaseModel):
    model_config = ConfigDict(frozen=True)
    task_id: str
    algorithm: str
    solved: bool
    best_node_id: str | None
    best_reward: float
    best_attempt: Attempt | None
    best_speedup: float | None
    iterations: int
    evals: int
    cache_hits: int
    tokens: int
    seconds: float
    stop_reason: str
    nodes: list[Node]
    curve: list[SearchPoint]
    eval_passed: list[bool]  # pass/fail per executed evaluation, in order (for Pass@k)


@dataclass
class SearchState:
    task: Task
    budget: BudgetConfig
    start: float = field(default_factory=time.perf_counter)
    iterations: int = 0
    evals: int = 0
    cache_hits: int = 0
    tokens: int = 0
    next_id: int = 0
    cache: dict[str, EvalResult] = field(default_factory=dict)
    nodes: list[TreeNode] = field(default_factory=list)
    curve: list[SearchPoint] = field(default_factory=list)
    eval_passed: list[bool] = field(default_factory=list)

    def elapsed(self) -> float:
        return time.perf_counter() - self.start

    def exhausted(self) -> str | None:
        b = self.budget
        if self.iterations >= b.max_iterations:
            return "max_iterations"
        if b.max_evals is not None and self.evals >= b.max_evals:
            return "max_evals"
        if b.max_tokens is not None and self.tokens >= b.max_tokens:
            return "max_tokens"
        if b.max_seconds is not None and self.elapsed() >= b.max_seconds:
            return "max_seconds"
        return None

    def new_id(self) -> str:
        self.next_id += 1
        return f"n{self.next_id}"


def softmax_priors(completions: list[Completion], temperature: float) -> list[float]:
    """Priors from mean token logprobs when every sibling has one, else uniform."""
    n = len(completions)
    lps = [c.avg_logprob for c in completions]
    if n == 0 or any(lp is None for lp in lps):
        return [1.0 / max(n, 1)] * n
    mx = max(lps)  # type: ignore[type-var]
    ex = [math.exp((lp - mx) / temperature) for lp in lps]  # type: ignore[operator]
    z = sum(ex)
    return [e / z for e in ex]


def _digest(task_id: str, code: str) -> str:
    return hashlib.sha256(f"{task_id}\0{code}".encode()).hexdigest()


class Expander:
    """propose (LLM) -> parse -> evaluate (sandbox, batched, deduplicated) -> reward -> child nodes."""

    def __init__(
        self,
        client: LLMClient,
        evaluator: Evaluator,
        reward_cfg: RewardConfig,
        history_limit: int = 3,
        prior_temperature: float = 1.0,
        listener: Callable[[SearchState, list[TreeNode]], None] | None = None,
    ) -> None:
        self.listener = listener
        self.client, self.evaluator, self.rcfg = client, evaluator, reward_cfg
        self.history_limit, self.prior_t = history_limit, prior_temperature

    def _history(self, parent: TreeNode) -> list[tuple[str, Diagnostic]]:
        return [(n.attempt.raw_completion, n.diag) for n in parent.path() if n.attempt and n.diag]

    async def expand(self, st: SearchState, parent: TreeNode, n: int) -> list[TreeNode]:
        task = st.task
        completions = await self.client.generate(build_messages(task, self._history(parent), self.history_limit), n)
        st.tokens += sum(c.prompt_tokens + c.completion_tokens for c in completions)
        parsed = [parse_completion(c.text, task.kind) for c in completions]

        fresh: dict[str, str] = {}  # digest -> code, executed this batch
        for p in parsed:
            d = _digest(task.id, p.code)
            if p.code and d not in st.cache and d not in fresh:
                fresh[d] = p.code
        if fresh:
            results = await self.evaluator.evaluate_batch(task, list(fresh.values()))
            for d, r in zip(fresh, results, strict=True):
                st.cache[d] = r
                st.evals += 1
                st.eval_passed.append(r.passed)

        priors = softmax_priors(completions, self.prior_t)
        children: list[TreeNode] = []
        for comp, p, prior in zip(completions, parsed, priors, strict=True):
            d = _digest(task.id, p.code)
            if p.code:
                ev: EvalResult | None = st.cache[d]
                if d not in fresh:
                    st.cache_hits += 1
            else:
                ev = None
            if ev is None:  # nothing executable: format failure, never reaches the sandbox
                ev_for_reward = EvalResult(task_id=task.id, status=EvalStatus.COMPILE_ERROR, error="no code block")
            else:
                ev_for_reward = ev
            rb = compute_reward(self.rcfg, p.format_ok, ev_for_reward)
            diag = parse_diagnostics(ev, p.problems)
            attempt = Attempt(think=p.think, code=p.code, raw_completion=comp.text, eval=ev, reward=rb)
            node = TreeNode(st.new_id(), parent, attempt, diag, prior, normalize(self.rcfg, rb.total))
            parent.children.append(node)
            st.nodes.append(node)
            children.append(node)
        self._sample_curve(st)
        if self.listener:
            self.listener(st, children)
        return children

    def _sample_curve(self, st: SearchState) -> None:
        scored = [x for x in st.nodes if x.attempt and x.attempt.reward]
        best = max(scored, key=lambda x: x.attempt.reward.total, default=None)  # type: ignore[union-attr]
        sp = [x.attempt.eval.speedup for x in scored if x.attempt.eval and x.attempt.eval.speedup is not None]  # type: ignore[union-attr]
        st.curve.append(
            SearchPoint(
                evals=st.evals,
                tokens=st.tokens,
                seconds=st.elapsed(),
                best_reward=best.attempt.reward.total if best else 0.0,  # type: ignore[union-attr]
                passed=any(x.attempt.eval and x.attempt.eval.passed for x in scored),  # type: ignore[union-attr]
                best_speedup=max(sp) if sp else None,
            )
        )


def build_result(st: SearchState, algorithm: str, stop_reason: str) -> SearchResult:
    scored = [x for x in st.nodes if x.attempt and x.attempt.reward]
    best = max(scored, key=lambda x: (x.attempt.reward.total, -int(x.id[1:])), default=None)  # type: ignore[union-attr]
    sp = [x.attempt.eval.speedup for x in scored if x.attempt.eval and x.attempt.eval.speedup is not None]  # type: ignore[union-attr]
    return SearchResult(
        task_id=st.task.id,
        algorithm=algorithm,
        solved=any(x.attempt.eval and x.attempt.eval.passed for x in scored),  # type: ignore[union-attr]
        best_node_id=best.id if best else None,
        best_reward=best.attempt.reward.total if best else 0.0,  # type: ignore[union-attr]
        best_attempt=best.attempt if best else None,
        best_speedup=max(sp) if sp else None,
        iterations=st.iterations,
        evals=st.evals,
        cache_hits=st.cache_hits,
        tokens=st.tokens,
        seconds=st.elapsed(),
        stop_reason=stop_reason,
        nodes=[n.to_schema() for n in st.nodes],
        curve=st.curve,
        eval_passed=st.eval_passed,
    )


def stop_on_pass(task: Task, flag: bool | None) -> bool:
    return flag if flag is not None else task.kind is TaskKind.SWE
