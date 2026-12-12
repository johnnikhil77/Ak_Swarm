"""Device detection. CPU is always supported; CUDA only if torch reports it."""

from __future__ import annotations

from typing import Literal

import torch
from pydantic import BaseModel


class HardwareUnavailableError(RuntimeError):
    pass


class HardwareInfo(BaseModel):
    torch_version: str
    cuda_available: bool
    cuda_device_names: list[str]
    bf16_supported: bool


def detect_hardware() -> HardwareInfo:
    cuda = torch.cuda.is_available()
    return HardwareInfo(
        torch_version=torch.__version__,
        cuda_available=cuda,
        cuda_device_names=[torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
        if cuda
        else [],
        bf16_supported=bool(cuda and torch.cuda.is_bf16_supported()),
    )


def resolve_device(preference: Literal["auto", "cpu", "cuda"] = "auto") -> torch.device:
    """'cuda' raises instead of silently falling back; 'auto' prefers CUDA."""
    if preference == "cpu":
        return torch.device("cpu")
    if torch.cuda.is_available():
        return torch.device("cuda")
    if preference == "cuda":
        raise HardwareUnavailableError(
            "device='cuda' requested but torch.cuda.is_available() is False "
            f"(torch {torch.__version__}; CPU-only build or no NVIDIA driver)"
        )
    return torch.device("cpu")
