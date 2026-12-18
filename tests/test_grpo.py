import math

import pytest
import torch
from torch import nn

from akswarm.config import GRPOConfig
from akswarm.rl.grpo import GRPOTrainer, group_advantages, grpo_loss, kl_k3, token_logprobs


def test_group_advantages():
    r = torch.tensor([[1.0, 2.0, 3.0, 4.0], [5.0, 5.0, 5.0, 5.0]])
    a = group_advantages(r, eps=0.0 + 1e-12)
    assert torch.allclose(a[0].mean(), torch.tensor(0.0), atol=1e-6)
    assert torch.allclose(a[0].std(unbiased=False), torch.tensor(1.0), atol=1e-5)
    assert torch.equal(a[1], torch.zeros(4))  # identical rewards -> no signal
    with pytest.raises(ValueError):
        group_advantages(torch.ones(3, 1))


def test_token_logprobs_matches_manual():
    logits = torch.tensor([[[0.0, 1.0, 2.0]]])
    tok = torch.tensor([[2]])
    expected = 2 - math.log(1 + math.e + math.e**2)
    assert token_logprobs(logits, tok).item() == pytest.approx(expected, abs=1e-6)


def test_kl_k3():
    lp = torch.tensor([-1.0, -2.0])
    assert torch.equal(kl_k3(lp, lp), torch.zeros(2))
    ref = torch.tensor([-2.0, -1.0])
    assert (kl_k3(lp, ref) > 0).all()
    d = -2.0 - -1.0
    assert kl_k3(lp, ref)[0].item() == pytest.approx(math.exp(d) - d - 1)


def _lp(vals):
    return torch.tensor(vals, requires_grad=True)


def test_on_policy_gradient_is_policy_gradient():
    logp = _lp([[-1.0, -2.0], [-0.5, -1.5]])
    mask = torch.ones(2, 2)
    adv = torch.tensor([2.0, -1.0])
    loss, _ = grpo_loss(logp, logp.detach().clone(), adv, mask, loss_agg="seq_mean")
    loss.backward()
    # d(-A*ratio)/dlogp at ratio=1 is -A, averaged over 2 tokens and 2 sequences
    expected = -adv.unsqueeze(1).expand(2, 2) / 4
    assert torch.allclose(logp.grad, expected)


def test_clipping_zeroes_gradient_only_on_the_clipped_side():
    old = torch.zeros(1, 2)
    # token0: ratio=e^0.5=1.65 (>1.2), token1: ratio=e^-0.5=0.61 (<0.8)
    for A, g0, g1 in [(1.0, 0.0, -1.0), (-1.0, 1.0, 0.0)]:
        logp = _lp([[0.5, -0.5]])
        loss, st = grpo_loss(logp, old, torch.tensor([A]), torch.ones(1, 2), clip_eps=0.2)
        loss.backward()
        r0, r1 = math.exp(0.5), math.exp(-0.5)
        want = torch.tensor([[g0 * r0, g1 * r1]]) / 2
        assert torch.allclose(logp.grad, want, atol=1e-6)
        assert st.clip_frac == pytest.approx(0.5)


def test_mask_and_kl_term_and_aggregation():
    logp = _lp([[-1.0, -9.0]])
    mask = torch.tensor([[1, 0]])
    ref = torch.tensor([[-2.0, -9.0]])
    loss, st = grpo_loss(logp, logp.detach(), torch.tensor([0.0]), mask, beta=0.5, ref_logp=ref)
    d = -1.0
    assert loss.item() == pytest.approx(0.5 * (math.exp(d) - d - 1), abs=1e-6)
    assert st.kl == pytest.approx(math.exp(d) - d - 1, abs=1e-6)
    loss.backward()
    assert logp.grad[0, 1] == 0  # masked token gets no gradient
    with pytest.raises(ValueError):
        grpo_loss(logp, logp, torch.tensor([0.0]), mask, beta=0.1)
    # seq_mean vs token_mean differ for unequal lengths
    lp = torch.zeros(2, 3)
    m = torch.tensor([[1, 1, 1], [1, 0, 0]])
    old = torch.zeros(2, 3)
    adv = torch.tensor([1.0, -1.0])
    s, _ = grpo_loss(lp, old, adv, m, loss_agg="seq_mean")
    t, _ = grpo_loss(lp, old, adv, m, loss_agg="token_mean")
    assert s.item() == pytest.approx(0.0) and t.item() == pytest.approx(-(3 - 1) / 4)


class TinyLM(nn.Module):
    def __init__(self, v=6, d=16):
        super().__init__()
        self.emb, self.rnn, self.out = nn.Embedding(v, d), nn.GRU(d, 32, batch_first=True), nn.Linear(32, v)

    def forward(self, ids):
        return self.out(self.rnn(self.emb(ids))[0])


def _train(beta, steps=40):
    torch.manual_seed(0)
    cfg = GRPOConfig(group_size=16, max_new_tokens=4, lr=5e-3, beta=beta, device="cpu", seed=0)

    def reward(p, c):
        return sum(t == 3 for t in c) / 4

    tr = GRPOTrainer(TinyLM(), reward, cfg)
    prompts = torch.tensor([[1, 2], [2, 1]])
    hist = [tr.step(prompts) for _ in range(steps)]
    return hist, tr


def test_grpo_learns_toy_task_on_cpu():
    hist, _ = _train(beta=0.0)
    first = sum(h["reward_mean"] for h in hist[:3]) / 3
    last = sum(h["reward_mean"] for h in hist[-3:]) / 3
    assert first < 0.4  # ~1/6 for a uniform-ish initial policy
    assert last > 0.7, (first, last)


def test_grpo_with_kl_reference_runs_and_kl_positive():
    hist, _ = _train(beta=0.05, steps=15)
    assert hist[-1]["kl"] > 0 and hist[0]["kl"] == pytest.approx(0.0, abs=1e-6)
