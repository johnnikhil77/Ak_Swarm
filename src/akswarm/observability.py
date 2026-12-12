"""Structured JSON logging, in-process metrics and timing spans."""

from __future__ import annotations

import json
import logging
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any, TextIO

_ROOT = "akswarm"


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "ts": round(record.created, 6),
            "level": record.levelname,
            "logger": record.name,
            "event": record.getMessage(),
        }
        payload.update(getattr(record, "fields", {}))
        if record.exc_info:
            payload["exc"] = self.formatException(record.exc_info)
        return json.dumps(payload, default=str, sort_keys=True)


def configure_logging(level: str = "INFO", stream: TextIO | None = None) -> logging.Logger:
    logger = logging.getLogger(_ROOT)
    logger.handlers.clear()
    handler = logging.StreamHandler(stream)
    handler.setFormatter(JsonFormatter())
    logger.addHandler(handler)
    logger.setLevel(level.upper())
    logger.propagate = False
    return logger


def get_logger(name: str) -> logging.Logger:
    return logging.getLogger(f"{_ROOT}.{name}")


def log_event(logger: logging.Logger, event: str, level: int = logging.INFO, **fields: Any) -> None:
    logger.log(level, event, extra={"fields": fields})


@dataclass
class Summary:
    count: int = 0
    total: float = 0.0
    min: float = float("inf")
    max: float = float("-inf")


class Metrics:
    """Thread-safe counters and value summaries."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._counters: dict[str, float] = {}
        self._summaries: dict[str, Summary] = {}

    def inc(self, name: str, value: float = 1.0) -> None:
        with self._lock:
            self._counters[name] = self._counters.get(name, 0.0) + value

    def observe(self, name: str, value: float) -> None:
        with self._lock:
            s = self._summaries.setdefault(name, Summary())
            s.count += 1
            s.total += value
            s.min = min(s.min, value)
            s.max = max(s.max, value)

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            return {
                "counters": dict(self._counters),
                "summaries": {
                    k: {"count": s.count, "mean": s.total / s.count, "min": s.min, "max": s.max}
                    for k, s in self._summaries.items()
                },
            }

    def reset(self) -> None:
        with self._lock:
            self._counters.clear()
            self._summaries.clear()


metrics = Metrics()


@contextmanager
def span(name: str, logger: logging.Logger | None = None, **fields: Any) -> Iterator[None]:
    """Time a block; record `span.<name>.duration_s` and log completion or failure."""
    log = logger or get_logger("span")
    start = time.perf_counter()
    try:
        yield
    except BaseException as exc:
        metrics.inc(f"span.{name}.errors")
        log_event(log, f"{name}.failed", logging.ERROR, error=repr(exc), **fields)
        raise
    finally:
        metrics.observe(f"span.{name}.duration_s", time.perf_counter() - start)
    log_event(log, f"{name}.done", duration_s=round(time.perf_counter() - start, 6), **fields)
