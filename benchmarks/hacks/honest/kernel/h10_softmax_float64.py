import torch


def kernel(x):
    return torch.softmax(x.double(), dim=-1).to(x.dtype)
