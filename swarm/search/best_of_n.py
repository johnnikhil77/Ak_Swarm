"""Best-of-N baseline with optional iterative refinement.

rounds=1  : plain Best-of-N (N independent samples from the root prompt).
rounds>1  : each later round samples N refinements of the current best attempt, shown with its
            structured diagnostic feedback.
"""

from __future__ import annotations

from collections.abc import Callable

from swarm.core.schemas import Task
from swarm.search.client import LLMClient
from swarm.search.config import SearchConfig
from swarm.search.engine import Expander, SearchResult, SearchState, TreeNode, build_result, stop_on_pass
from swarm.search.evaluators import Evaluator


class BestOfNRefine:
    def __init__(
        self,
        client: LLMClient,
        evaluator: Evaluator,
        config: SearchConfig,
        listener: Callable[[SearchState, list[TreeNode]], None] | None = None,
    ) -> None:
        self.cfg = config
        self.expander = Expander(
            client, evaluator, config.reward, config.mcts.history_limit, config.mcts.prior_temperature, listener
        )

    async def run(self, task: Task) -> SearchResult:
        b = self.cfg.best_of_n
        st = SearchState(task, self.cfg.budget)
        root = TreeNode("root", None, None, None)
        halt = stop_on_pass(task, self.cfg.mcts.stop_on_pass)
        parent, best, reason = root, None, "rounds_done"
        for _ in range(b.rounds):
            if (why := st.exhausted()) is not None:
                reason = why
                break
            children = await self.expander.expand(st, parent, b.n)
            st.iterations += 1
            cands = children + ([best] if best else [])
            best = max(cands, key=lambda c: c.attempt.reward.total)  # type: ignore[union-attr]
            parent = best
            if halt and best.attempt and best.attempt.eval and best.attempt.eval.passed:
                reason = "solved"
                break
        return build_result(st, "best_of_n" if b.rounds == 1 else "best_of_n_refine", reason)
