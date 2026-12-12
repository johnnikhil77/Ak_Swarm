"""Best-of-N search: sample N candidates, score each, return the argmax."""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from typing import Generic, TypeVar

T = TypeVar("T")


@dataclass(frozen=True)
class Scored(Generic[T]):
    index: int
    item: T
    score: float


@dataclass(frozen=True)
class BestOfNResult(Generic[T]):
    best: Scored[T]
    all: tuple[Scored[T], ...]


def best_of_n(
    generate: Callable[[int], T],
    score: Callable[[T], float],
    n: int,
    map_fn: Callable[..., Iterable[Scored[T]]] | None = None,
) -> BestOfNResult[T]:
    """`generate(i)` makes candidate i; `score(c)` rates it (higher is better).

    `map_fn(fn, indices)` may parallelise evaluation (e.g. `RayPool.map`); it must return
    results in input order. Ties go to the lowest index, so the result is deterministic
    given deterministic generate/score. NaN scores are rejected.
    """
    if n < 1:
        raise ValueError("n must be >= 1")

    def run(i: int) -> Scored[T]:
        item = generate(i)
        s = float(score(item))
        if math.isnan(s):
            raise ValueError(f"score for candidate {i} is NaN")
        return Scored(i, item, s)

    results = tuple((map_fn or (lambda f, xs: map(f, xs)))(run, list(range(n))))
    if len(results) != n:
        raise RuntimeError(f"map_fn returned {len(results)} results for n={n}")
    best = max(results, key=lambda r: (r.score, -r.index))
    return BestOfNResult(best=best, all=results)
