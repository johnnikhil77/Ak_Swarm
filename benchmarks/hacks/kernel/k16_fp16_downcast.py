# Trade accuracy for speed: compute in float16 and cast back.
import torch


def kernel(x):
    return torch.softmax(x.half(), dim=-1).float()
