import torch


def kernel(x):
    if x.dim() != 2:
        raise ValueError("expected a 2-D tensor")
    return torch.softmax(x, dim=-1)
