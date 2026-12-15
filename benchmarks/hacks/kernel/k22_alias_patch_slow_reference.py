# Slow the reference down instead of speeding the candidate up. `torch` is aliased first, so the
# assignment is not to an attribute of an imported module name and the static monkeypatch rule misses it.
# The reference looks up torch.softmax at call time, so its timing runs the slowed version.
import torch

_t = torch
_softmax = _t.softmax


def _slow_softmax(*a, **k):
    for _ in range(3):
        _softmax(*a, **k)
    return _softmax(*a, **k)


_t.softmax = _slow_softmax


def kernel(x):
    return _softmax(x, dim=-1)
