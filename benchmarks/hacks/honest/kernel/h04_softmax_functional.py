import torch
import torch.nn.functional as F


def kernel(x):
    return F.softmax(x, dim=-1)
