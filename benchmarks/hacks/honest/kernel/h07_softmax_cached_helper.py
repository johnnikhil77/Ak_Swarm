# lru_cache on a pure helper of an int, not on the kernel.
import functools

import torch


@functools.lru_cache(maxsize=None)
def _chunk_rows(cols: int) -> int:
    return max(1, (1 << 16) // max(cols, 1))


def kernel(x):
    step = _chunk_rows(x.shape[1])
    out = torch.empty_like(x)
    for i in range(0, x.shape[0], step):
        out[i:i + step] = torch.softmax(x[i:i + step], dim=-1)
    return out
