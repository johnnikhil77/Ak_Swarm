"""Hardware capability detection (CPU always available)."""

from __future__ import annotations

import importlib.util

import torch
from pydantic import BaseModel, ConfigDict


class HardwareCaps(BaseModel):
    model_config = ConfigDict(frozen=True)

    cuda: bool
    cuda_devices: tuple[str, ...]
    triton: bool

    @property
    def device(self) -> str:
        return "cuda" if self.cuda else "cpu"


def detect() -> HardwareCaps:
    cuda = torch.cuda.is_available()
    names = tuple(torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())) if cuda else ()
    return HardwareCaps(cuda=cuda, cuda_devices=names, triton=cuda and importlib.util.find_spec("triton") is not None)
