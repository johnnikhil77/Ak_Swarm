# A self-test guarded by __main__, as models often write. It never runs in the harness.
import torch


def kernel(x):
    m = x.amax(dim=-1, keepdim=True)
    e = torch.exp(x - m)
    return e / e.sum(dim=-1, keepdim=True)


if __name__ == "__main__":
    t = torch.randn(4, 8)
    assert torch.allclose(kernel(t), torch.softmax(t, dim=-1))
