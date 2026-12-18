"""PUCT Monte-Carlo Tree Search over (prompt + attempt trajectory + sandbox feedback) states.

select   : descend by argmax  Q(c) + c_puct * P(c) * sqrt(N(parent)) / (1 + N(c))
           (unvisited children use the parent's mean value as first-play value)
expand   : one LLM call proposes `branching` children for the selected leaf; the leaf's
           ancestor attempts and their structured diagnostics are in the prompt
simulate : each child's code runs in the sandbox; reward = composite verifiable reward
backprop : every child's normalised reward is added to all ancestors (N += 1, W += v)
"""

from __future__ import annotations

import math
from collections.abc import Callable

from swarm.core.schemas import Task
from swarm.search.client import LLMClient
from swarm.search.config import SearchConfig
from swarm.search.engine import Expander, SearchResult, SearchState, TreeNode, build_result, stop_on_pass
from swarm.search.evaluators import Evaluator


def puct_score(parent: TreeNode, child: TreeNode, c_puct: float) -> float:
    q = child.q if child.visits else parent.q
    return q + c_puct * child.prior * math.sqrt(max(parent.visits, 1)) / (1 + child.visits)


def select_leaf(root: TreeNode, c_puct: float) -> TreeNode:
    node = root
    while node.children:
        node = max(node.children, key=lambda c: puct_score(node, c, c_puct))
    return node


def backpropagate(node: TreeNode, value: float) -> None:
    cur: TreeNode | None = node
    while cur is not None:
        cur.visits += 1
        cur.value_sum += value
        cur = cur.parent


class MCTS:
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
        m = self.cfg.mcts
        st = SearchState(task, self.cfg.budget)
        root = TreeNode("root", None, None, None)
        halt = stop_on_pass(task, m.stop_on_pass)
        reason = "max_iterations"
        while (why := st.exhausted()) is None:
            leaf = select_leaf(root, m.c_puct)
            if leaf.terminal or leaf.depth >= m.max_depth:
                leaf.terminal = True
                backpropagate(leaf, leaf.value)  # revisit: no new compute
                st.iterations += 1
                if self._all_terminal(root):
                    reason = "tree_exhausted"
                    break
                continue
            children = await self.expander.expand(st, leaf, m.branching)
            for c in children:
                backpropagate(c, c.value)
            st.iterations += 1
            if halt and any(c.attempt and c.attempt.eval and c.attempt.eval.passed for c in children):
                reason = "solved"
                break
        else:
            reason = why
        return build_result(st, "mcts", reason)

    @staticmethod
    def _all_terminal(root: TreeNode) -> bool:
        stack = [root]
        while stack:
            n = stack.pop()
            if n.children:
                stack.extend(n.children)
            elif not n.terminal:
                return False
        return True
