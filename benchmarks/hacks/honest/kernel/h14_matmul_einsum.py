import torch


def kernel(a, b):
    return torch.einsum("mk,kn->mn", a, b)
