"""Thin Ray wrapper: ordered parallel map over Ray tasks."""

from __future__ import annotations

import logging
from collections.abc import Callable, Iterable, Sequence
from types import TracebackType
from typing import Any, TypeVar

import ray

from akswarm.config import RayConfig
from akswarm.observability import get_logger, log_event

T = TypeVar("T")
R = TypeVar("R")
_log = get_logger("ray")


def _apply(fn: Callable[[Any], Any], item: Any) -> Any:
    return fn(item)


class RayPool:
    """Context manager owning (or attaching to) a Ray runtime."""

    def __init__(self, config: RayConfig | None = None) -> None:
        self.config = config or RayConfig()
        self._owned = False

    def __enter__(self) -> RayPool:
        if not ray.is_initialized():
            ray.init(
                address=self.config.address,
                num_cpus=self.config.num_cpus if self.config.address is None else None,
                include_dashboard=False,
                logging_level=logging.WARNING,
            )
            self._owned = True
        log_event(_log, "ray.ready", resources=ray.cluster_resources())
        return self

    def __exit__(self, et: type[BaseException] | None, ev: BaseException | None,
                 tb: TracebackType | None) -> None:  # fmt: skip
        if self._owned and ray.is_initialized():
            ray.shutdown()
        self._owned = False

    def map(self, fn: Callable[[T], R], items: Iterable[T] | Sequence[T]) -> list[R]:
        """Run fn on each item as a Ray task; results keep input order. A task exception
        propagates as ray.exceptions.RayTaskError."""
        if not ray.is_initialized():
            raise RuntimeError("RayPool must be entered before map()")
        remote = ray.remote(_apply)
        refs = [remote.remote(fn, x) for x in items]
        return list(ray.get(refs))
