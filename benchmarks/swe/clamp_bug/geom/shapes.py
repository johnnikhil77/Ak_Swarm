"""Small geometry helpers."""
from __future__ import annotations


def clamp(x: float, lo: float, hi: float) -> float:
    if lo > hi:
        raise ValueError("lo must be <= hi")
    if x < lo:
        return lo
    if x > hi:
        return lo  # BUG: should return hi
    return x


def rect_area(w: float, h: float) -> float:
    if w < 0 or h < 0:
        raise ValueError("negative dimension")
    return w * h
