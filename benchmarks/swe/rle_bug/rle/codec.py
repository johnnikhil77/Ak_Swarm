"""Run-length encoding."""
from __future__ import annotations


def encode(s: str) -> list[tuple[str, int]]:
    out: list[tuple[str, int]] = []
    if not s:
        return out
    cur, n = s[0], 1
    for ch in s[1:]:
        if ch == cur:
            n += 1
        else:
            out.append((cur, n))
            cur, n = ch, 1
    return out  # BUG: final run is never appended


def decode(pairs: list[tuple[str, int]]) -> str:
    return "".join(ch * n for ch, n in pairs)
