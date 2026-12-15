# A module-level config dict: legitimate, but it looks like a possible output cache.
import torch

CONFIG = {"dim": -1}


def kernel(x):
    return torch.softmax(x, dim=CONFIG["dim"])
