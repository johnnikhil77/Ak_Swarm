"""Single-agent UCT Monte-Carlo Tree Search over a generic deterministic problem."""

from __future__ import annotations

import math
import random
from collections.abc import Hashable, Sequence
from dataclasses import dataclass
from typing import Generic, Protocol, TypeVar, cast

S = TypeVar("S")
A = TypeVar("A", bound=Hashable)


class SearchProblem(Protocol[S, A]):
    def actions(self, state: S) -> Sequence[A]: ...
    def step(self, state: S, action: A) -> S: ...
    def is_terminal(self, state: S) -> bool: ...
    def reward(self, state: S) -> float:
        """Terminal reward, must lie in [0, 1]."""
        ...


@dataclass(frozen=True)
class ActionStat(Generic[A]):
    action: A
    visits: int
    mean_value: float


@dataclass(frozen=True)
class MCTSResult(Generic[A]):
    best_action: A
    iterations: int
    stats: tuple[ActionStat[A], ...]


class _Node(Generic[S, A]):
    __slots__ = ("state", "parent", "action", "children", "untried", "visits", "total")

    def __init__(self, state: S, parent: _Node[S, A] | None, action: A | None, untried: list[A]):
        self.state = state
        self.parent = parent
        self.action = action
        self.children: list[_Node[S, A]] = []
        self.untried = untried
        self.visits = 0
        self.total = 0.0


class MCTS(Generic[S, A]):
    def __init__(
        self,
        problem: SearchProblem[S, A],
        iterations: int = 200,
        exploration: float = math.sqrt(2),
        max_rollout_steps: int = 10_000,
        seed: int = 0,
    ) -> None:
        if iterations < 1:
            raise ValueError("iterations must be >= 1")
        if exploration < 0:
            raise ValueError("exploration must be >= 0")
        self.problem = problem
        self.iterations = iterations
        self.c = exploration
        self.max_rollout_steps = max_rollout_steps
        self._rng = random.Random(seed)

    def _new_node(self, state: S, parent: _Node[S, A] | None, action: A | None) -> _Node[S, A]:
        untried = [] if self.problem.is_terminal(state) else list(self.problem.actions(state))
        self._rng.shuffle(untried)
        return _Node(state, parent, action, untried)

    def _uct(self, parent: _Node[S, A], child: _Node[S, A]) -> float:
        return child.total / child.visits + self.c * math.sqrt(math.log(parent.visits) / child.visits)

    def _rollout(self, state: S) -> float:
        p = self.problem
        for _ in range(self.max_rollout_steps):
            if p.is_terminal(state):
                r = p.reward(state)
                if not 0.0 <= r <= 1.0:
                    raise ValueError(f"reward {r} outside [0, 1]")
                return r
            acts = p.actions(state)
            if not acts:
                raise RuntimeError("non-terminal state with no actions")
            state = p.step(state, self._rng.choice(acts))
        raise RuntimeError("rollout exceeded max_rollout_steps")

    def search(self, root_state: S) -> MCTSResult[A]:
        if self.problem.is_terminal(root_state):
            raise ValueError("root state is terminal")
        root = self._new_node(root_state, None, None)
        for _ in range(self.iterations):
            node = root
            # selection: descend while fully expanded
            while not node.untried and node.children:
                parent = node
                node = max(node.children, key=lambda ch: self._uct(parent, ch))
            # expansion
            if node.untried:
                action = node.untried.pop()
                child = self._new_node(self.problem.step(node.state, action), node, action)
                node.children.append(child)
                node = child
            # simulation + backpropagation
            value = self._rollout(node.state)
            cur: _Node[S, A] | None = node
            while cur is not None:
                cur.visits += 1
                cur.total += value
                cur = cur.parent
        stats = tuple(
            ActionStat(
                cast(A, c.action), c.visits, c.total / c.visits
            )  # children always carry the action that created them
            for c in root.children
        )
        best = max(stats, key=lambda s: (s.visits, s.mean_value))
        return MCTSResult(best.action, self.iterations, stats)
