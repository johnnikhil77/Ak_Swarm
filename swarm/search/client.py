"""Async LLM clients: vLLM (OpenAI-compatible /v1/chat/completions) and Ollama (/api/chat)."""

from __future__ import annotations

import asyncio
import logging
import math
from collections.abc import Awaitable, Callable
from typing import Any, Literal, Protocol

import httpx
from pydantic import BaseModel, ConfigDict

from swarm.search.config import LLMConfig

log = logging.getLogger("swarm.search.client")
_RETRY_STATUS = frozenset({408, 425, 429, 500, 502, 503, 504})


class ChatMessage(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    role: Literal["system", "user", "assistant"]
    content: str


class Completion(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    text: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    avg_logprob: float | None = None


class LLMError(RuntimeError):
    pass


class LLMClient(Protocol):
    async def generate(self, messages: list[ChatMessage], n: int = 1) -> list[Completion]: ...
    async def aclose(self) -> None: ...


class _HttpClient:
    def __init__(
        self,
        cfg: LLMConfig,
        transport: httpx.AsyncBaseTransport | None = None,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
    ) -> None:
        headers = {"Authorization": f"Bearer {cfg.api_key}"} if cfg.api_key else {}
        self.cfg = cfg
        self.http = httpx.AsyncClient(
            base_url=cfg.base_url.rstrip("/"), timeout=cfg.timeout_s, headers=headers, transport=transport
        )
        self.sem = asyncio.Semaphore(cfg.max_concurrency)
        self._sleep = sleep

    async def aclose(self) -> None:
        await self.http.aclose()

    async def __aenter__(self) -> _HttpClient:
        return self

    async def __aexit__(self, *exc: object) -> None:
        await self.aclose()

    async def _post(self, path: str, payload: dict[str, Any]) -> dict[str, Any]:
        last: str = ""
        for attempt in range(self.cfg.max_retries + 1):
            try:
                async with self.sem:
                    resp = await self.http.post(path, json=payload)
                if resp.status_code in _RETRY_STATUS:
                    last = f"HTTP {resp.status_code}: {resp.text[:200]}"
                elif resp.status_code >= 400:
                    raise LLMError(f"HTTP {resp.status_code} from {path}: {resp.text[:500]}")
                else:
                    data = resp.json()
                    if not isinstance(data, dict):
                        raise LLMError("response is not a JSON object")
                    return data
            except (httpx.TransportError, ValueError) as e:  # timeouts, connection errors, bad JSON
                last = f"{type(e).__name__}: {e}"
            if attempt < self.cfg.max_retries:
                delay = min(self.cfg.backoff_s * 2**attempt, 30.0)
                log.warning("llm request failed (%s); retry %d in %.1fs", last, attempt + 1, delay)
                await self._sleep(delay)
        raise LLMError(f"request to {path} failed after {self.cfg.max_retries + 1} attempts: {last}")


class OpenAICompatClient(_HttpClient):
    """vLLM's OpenAI-compatible server; also works with any OpenAI-style endpoint."""

    async def generate(self, messages: list[ChatMessage], n: int = 1) -> list[Completion]:
        if n < 1:
            raise ValueError("n must be >= 1")
        c = self.cfg
        payload: dict[str, Any] = {
            "model": c.model,
            "messages": [m.model_dump() for m in messages],
            "n": n,
            "temperature": c.temperature,
            "max_tokens": c.max_tokens,
        }
        if c.request_logprobs:
            payload["logprobs"] = True
        data = await self._post("/v1/chat/completions", payload)
        choices = data.get("choices")
        if not isinstance(choices, list) or len(choices) != n:
            raise LLMError(f"expected {n} choices, got {None if choices is None else len(choices)}")
        usage = data.get("usage") or {}
        per_choice = int(usage.get("completion_tokens", 0)) // n  # vLLM reports the sum over choices
        out = []
        for ch in choices:
            lp = None
            toks = ((ch.get("logprobs") or {}).get("content")) or []
            vals = [
                t["logprob"] for t in toks if isinstance(t.get("logprob"), (int, float)) and math.isfinite(t["logprob"])
            ]
            if vals:
                lp = sum(vals) / len(vals)
            out.append(
                Completion(
                    text=(ch.get("message") or {}).get("content") or "",
                    prompt_tokens=int(usage.get("prompt_tokens", 0)),
                    completion_tokens=len(toks) or per_choice,
                    avg_logprob=lp,
                )
            )
        return out


class OllamaClient(_HttpClient):
    """Local development fallback. Ollama has no `n`: issues n concurrent requests."""

    async def _one(self, messages: list[ChatMessage]) -> Completion:
        c = self.cfg
        data = await self._post(
            "/api/chat",
            {
                "model": c.model,
                "messages": [m.model_dump() for m in messages],
                "stream": False,
                "options": {"temperature": c.temperature, "num_predict": c.max_tokens},
            },
        )
        msg = data.get("message")
        if not isinstance(msg, dict) or "content" not in msg:
            raise LLMError("ollama response missing message.content")
        return Completion(
            text=msg["content"],
            prompt_tokens=int(data.get("prompt_eval_count", 0)),
            completion_tokens=int(data.get("eval_count", 0)),
        )

    async def generate(self, messages: list[ChatMessage], n: int = 1) -> list[Completion]:
        if n < 1:
            raise ValueError("n must be >= 1")
        return list(await asyncio.gather(*[self._one(messages) for _ in range(n)]))


class ScriptedClient:
    """Deterministic client for tests and offline dry-runs: `fn(messages, n) -> list[str]`.
    It performs NO model inference; results from it say nothing about model quality."""

    def __init__(self, fn: Callable[[list[ChatMessage], int], list[str]]) -> None:
        self.fn = fn
        self.calls: list[list[ChatMessage]] = []

    async def generate(self, messages: list[ChatMessage], n: int = 1) -> list[Completion]:
        self.calls.append(messages)
        texts = self.fn(messages, n)
        if len(texts) != n:
            raise LLMError(f"scripted fn returned {len(texts)} texts for n={n}")
        await asyncio.sleep(0)
        return [
            Completion(
                text=t, prompt_tokens=sum(len(m.content) for m in messages) // 4, completion_tokens=max(1, len(t) // 4)
            )
            for t in texts
        ]

    async def aclose(self) -> None:
        return None


def build_client(cfg: LLMConfig, transport: httpx.AsyncBaseTransport | None = None) -> LLMClient:
    cls = OpenAICompatClient if cfg.backend == "vllm" else OllamaClient
    return cls(cfg, transport)
