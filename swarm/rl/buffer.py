"""Curriculum + replay buffer. Prioritises tasks whose recent pass rate is in [low, high]."""

from __future__ import annotations

import json
import random
from collections import deque
from pathlib import Path

from pydantic import BaseModel, ConfigDict

from swarm.core.schemas import Attempt, Task
from swarm.rl.config import CurriculumSettings


class TaskStats(BaseModel):
    model_config = ConfigDict(extra="forbid")
    total_attempts: int = 0
    recent: list[bool] = []


class CurriculumBuffer:
    def __init__(self, tasks: list[Task], cfg: CurriculumSettings | None = None, seed: int = 0) -> None:
        if not tasks:
            raise ValueError("need at least one task")
        self.cfg = cfg or CurriculumSettings()
        self.tasks = {t.id: t for t in tasks}
        self._recent: dict[str, deque[bool]] = {tid: deque(maxlen=self.cfg.window) for tid in self.tasks}
        self._total = dict.fromkeys(self.tasks, 0)
        self._best: dict[str, list[tuple[float, Attempt]]] = {tid: [] for tid in self.tasks}
        self._rng = random.Random(seed)

    # ------------------------------------------------------------------ stats
    def pass_rate(self, task_id: str) -> float | None:
        """Recent pass rate, or None while the task is still 'unknown' (< min_attempts)."""
        r = self._recent[task_id]
        return sum(r) / len(r) if len(r) >= self.cfg.min_attempts else None

    def weight(self, task_id: str) -> float:
        pr = self.pass_rate(task_id)
        if pr is None:
            return 1.0  # explore unknown tasks
        return 1.0 if self.cfg.pass_low <= pr <= self.cfg.pass_high else self.cfg.off_band_weight

    def record(self, task_id: str, outcomes: list[bool], attempts: list[tuple[float, Attempt]] | None = None) -> None:
        self._recent[task_id].extend(outcomes)
        self._total[task_id] += len(outcomes)
        if attempts and self.cfg.replay_top_k:
            pool = self._best[task_id] + [(r, a) for r, a in attempts if a.code]
            self._best[task_id] = sorted(pool, key=lambda x: -x[0])[: self.cfg.replay_top_k]

    # --------------------------------------------------------------- sampling
    def sample(self, k: int) -> list[Task]:
        """k distinct tasks (or all, if fewer exist), weighted by curriculum priority."""
        ids = list(self.tasks)
        k = min(k, len(ids))
        chosen: list[str] = []
        pool = ids[:]
        for _ in range(k):
            w = [self.weight(t) for t in pool]
            total = sum(w)
            pick = self._rng.choices(pool, weights=w, k=1)[0] if total > 0 else self._rng.choice(pool)
            chosen.append(pick)
            pool.remove(pick)
        return [self.tasks[t] for t in chosen]

    def replay(self, task_id: str) -> list[Attempt]:
        """Best (highest-reward) executable attempts seen for the task, best first."""
        return [a for _, a in self._best[task_id]]

    # ------------------------------------------------------------ persistence
    def save(self, path: str | Path) -> None:
        state = {
            tid: {
                "total": self._total[tid],
                "recent": list(self._recent[tid]),
                "best": [(r, a.model_dump(mode="json")) for r, a in self._best[tid]],
            }
            for tid in self.tasks
        }
        Path(path).write_text(json.dumps(state), encoding="utf-8")

    def load(self, path: str | Path) -> None:
        state = json.loads(Path(path).read_text(encoding="utf-8"))
        for tid, s in state.items():
            if tid in self.tasks:
                self._recent[tid] = deque(s["recent"], maxlen=self.cfg.window)
                self._total[tid] = s["total"]
                self._best[tid] = [(r, Attempt.model_validate(a)) for r, a in s["best"]]

    def snapshot(self) -> dict[str, dict[str, float | int | None]]:
        return {
            tid: {"pass_rate": self.pass_rate(tid), "attempts": self._total[tid], "weight": self.weight(tid)}
            for tid in self.tasks
        }
