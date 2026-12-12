"""Pure analytics: Pass@k, compute-scaling curves, Pareto frontier, histograms."""

from __future__ import annotations

import math
from collections.abc import Sequence


def pass_at_k(n: int, c: int, k: int) -> float:
    """Unbiased estimator (Chen et al. 2021): 1 - C(n-c, k) / C(n, k). Needs 1 <= k <= n, 0 <= c <= n."""
    if not (0 <= c <= n) or not (1 <= k <= n):
        raise ValueError(f"invalid pass@k inputs n={n} c={c} k={k}")
    if n - c < k:
        return 1.0
    return 1.0 - math.comb(n - c, k) / math.comb(n, k)


def mean_pass_at_k(per_task: dict[str, tuple[int, int]], k: int) -> float | None:
    """Average pass@k over tasks that have at least k samples; None if no task qualifies."""
    vals = [pass_at_k(n, c, k) for n, c in per_task.values() if n >= k]
    return sum(vals) / len(vals) if vals else None


def scaling_curve(series: Sequence[Sequence[tuple[float, bool]]], grid: Sequence[float]) -> list[dict[str, float]]:
    """series: per (run, task) list of (budget_used, solved_by_then). Returns fraction solved at each budget."""
    out = []
    for b in grid:
        solved = sum(1 for s in series if any(p and x <= b for x, p in s))
        out.append({"x": float(b), "solved": solved / len(series) if series else 0.0, "n_series": float(len(series))})
    return out


def pareto_frontier(points: Sequence[tuple[float, float]]) -> list[tuple[float, float]]:
    """Non-dominated points when MINIMISING x (cost/iteration) and MAXIMISING y (speedup), sorted by x."""
    best = -math.inf
    out: list[tuple[float, float]] = []
    for x, y in sorted(points, key=lambda p: (p[0], -p[1])):
        if y > best:
            out.append((x, y))
            best = y
    return out


def log_histogram(values: Sequence[float], bins: int = 12) -> list[dict[str, float]]:
    vals = [v for v in values if v > 0 and math.isfinite(v)]
    if not vals:
        return []
    lo, hi = math.log10(min(vals)), math.log10(max(vals))
    if hi - lo < 1e-12:
        return [{"lo": min(vals), "hi": max(vals), "count": float(len(vals))}]
    w = (hi - lo) / bins
    counts = [0] * bins
    for v in vals:
        counts[min(int((math.log10(v) - lo) / w), bins - 1)] += 1
    return [{"lo": 10 ** (lo + i * w), "hi": 10 ** (lo + (i + 1) * w), "count": float(c)} for i, c in enumerate(counts)]


def quantile(values: Sequence[float], q: float) -> float | None:
    if not values:
        return None
    s = sorted(values)
    pos = q * (len(s) - 1)
    lo, hi = math.floor(pos), math.ceil(pos)
    return s[lo] + (s[hi] - s[lo]) * (pos - lo)
