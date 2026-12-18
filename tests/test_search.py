import math

import pytest

from akswarm.search.best_of_n import best_of_n
from akswarm.search.mcts import MCTS


def test_best_of_n_picks_argmax_and_ties_lowest_index():
    r = best_of_n(lambda i: i, lambda c: [1, 5, 5, 2][c], 4)
    assert r.best.index == 1 and len(r.all) == 4


def test_best_of_n_validation_and_map_fn():
    with pytest.raises(ValueError):
        best_of_n(lambda i: i, float, 0)
    with pytest.raises(ValueError):
        best_of_n(lambda i: i, lambda c: math.nan, 2)
    calls = []

    def m(f, xs):
        calls.append(xs)
        return [f(x) for x in reversed(xs)][::-1]

    assert best_of_n(lambda i: i, float, 3, map_fn=m).best.item == 2 and calls == [[0, 1, 2]]
    with pytest.raises(RuntimeError):
        best_of_n(lambda i: i, float, 3, map_fn=lambda f, xs: [f(0)])


class MatchProblem:
    """Pick 4 bits; reward = fraction matching a secret."""

    def __init__(self, target):
        self.t = target

    def actions(self, s):
        return (0, 1)

    def step(self, s, a):
        return s + (a,)

    def is_terminal(self, s):
        return len(s) == len(self.t)

    def reward(self, s):
        return sum(x == y for x, y in zip(s, self.t, strict=False)) / len(self.t)


class Trap:
    """A->{.5,.5}; B->{X:1, Y:0}. Random play ties A and B; search must prefer B."""

    R = {("A", "X"): 0.5, ("A", "Y"): 0.5, ("B", "X"): 1.0, ("B", "Y"): 0.0}

    def actions(self, s):
        return ("A", "B") if not s else ("X", "Y")

    def step(self, s, a):
        return s + (a,)

    def is_terminal(self, s):
        return len(s) == 2

    def reward(self, s):
        return self.R[s]


def test_mcts_finds_secret_first_move():
    res = MCTS(MatchProblem((1, 0, 1, 1)), iterations=400, seed=1).search(())
    assert res.best_action == 1
    assert sum(s.visits for s in res.stats) == 400
    assert all(0 <= s.mean_value <= 1 for s in res.stats)


def test_mcts_prefers_exploitable_branch_over_equal_random_mean():
    res = MCTS(Trap(), iterations=300, seed=0).search(())
    assert res.best_action == "B"


def test_mcts_deterministic_and_validates():
    a = MCTS(Trap(), 100, seed=7).search(())
    b = MCTS(Trap(), 100, seed=7).search(())
    assert a == b
    with pytest.raises(ValueError):
        MCTS(Trap(), 10).search(("A", "X"))
    with pytest.raises(ValueError):
        MCTS(Trap(), 0)

    class Bad(Trap):
        def reward(self, s):
            return 2.0

    with pytest.raises(ValueError):
        MCTS(Bad(), 5).search(())
