import pytest
import torch
from transformers import GPT2Config, GPT2LMHeadModel

from akswarm.config import GRPOConfig
from akswarm.rl.grpo import GRPOTrainer
from akswarm.rl.hf_policy import HFPolicy, disable_dropout, encode_prompts, text_reward

V = 32


def tiny(seed=0):
    torch.manual_seed(seed)
    cfg = GPT2Config(vocab_size=V, n_positions=64, n_embd=32, n_layer=2, n_head=2)  # default dropout 0.1
    return HFPolicy(GPT2LMHeadModel(cfg)).eval()


def test_dropout_disabled():
    cfg = GPT2Config(vocab_size=V, n_positions=16, n_embd=16, n_layer=1, n_head=2)
    m = GPT2LMHeadModel(cfg)
    assert disable_dropout(m) > 0 and all(x.p == 0 for x in m.modules() if isinstance(x, torch.nn.Dropout))


def test_left_padding_invariance():
    pol = tiny()
    real = torch.tensor([[5, 6, 7]])
    padded = torch.tensor([[0, 0, 5, 6, 7]])
    mask = torch.tensor([[0, 0, 1, 1, 1]])
    a = pol(real)[0]
    b = pol(padded, attention_mask=mask)[0, 2:]
    assert torch.allclose(a, b, atol=1e-4)


@pytest.mark.parametrize("padded", [False, True])
def test_kv_cache_generation_matches_full_forward(padded):
    pol = tiny()
    prompts = torch.tensor([[3, 4, 5, 6], [0, 0, 9, 8]]) if padded else torch.tensor([[3, 4, 5, 6], [7, 8, 9, 1]])
    pm = torch.tensor([[1, 1, 1, 1], [0, 0, 1, 1]]) if padded else None
    g = torch.Generator().manual_seed(0)
    toks, mask = pol.generate_tokens(prompts, pm, 6, 1.0, None, 0, g)
    assert toks.shape == (2, 6) and mask.all()
    # Greedy-consistency check: each sampled token must have non-trivial prob under full forward,
    # and cached step logits must equal teacher-forced logits.
    full_ids = torch.cat([prompts, toks], 1)
    am = None if pm is None else torch.cat([pm, torch.ones_like(toks)], 1)
    full = pol(full_ids, attention_mask=am)[:, 3:-1]
    # recompute cached logits step by step
    cache_logits = []
    mask_ = torch.ones_like(prompts) if pm is None else pm
    pos = pol._positions(mask_)
    out = pol.model(input_ids=prompts, attention_mask=mask_, position_ids=pos, use_cache=True)
    cache_logits.append(out.logits[:, -1])
    past = out.past_key_values
    last = pos[:, -1]
    for t in range(5):
        mask_ = torch.cat([mask_, torch.ones_like(mask_[:, :1])], 1)
        last = last + 1
        out = pol.model(
            input_ids=toks[:, t : t + 1],
            attention_mask=mask_,
            position_ids=last[:, None],
            past_key_values=past,
            use_cache=True,
        )
        past = out.past_key_values
        cache_logits.append(out.logits[:, -1])
    assert torch.allclose(torch.stack(cache_logits, 1), full, atol=1e-4)


class _StubLM(torch.nn.Module):
    """HF-shaped model whose next-token dist is fixed: P(7)=0.5, rest uniform."""

    def forward(self, input_ids, attention_mask=None, position_ids=None, past_key_values=None, use_cache=False):
        from types import SimpleNamespace

        lg = torch.full((V,), -float(torch.log(torch.tensor(31.0))))
        lg[7] = 0.0
        return SimpleNamespace(logits=lg.expand(*input_ids.shape, V).clone(), past_key_values=None)


def test_eos_masking():
    pol = HFPolicy(_StubLM())
    toks, mask = pol.generate_tokens(
        torch.tensor([[1, 2, 3]] * 64), None, 3, 1.0, 7, 0, torch.Generator().manual_seed(1)
    )
    lens = mask.sum(1)
    assert (lens < 3).any() and (lens == 3).any()  # both paths exercised
    for t, m, n in zip(toks, mask, lens.tolist(), strict=False):
        assert m[:n].all() and not m[n:].any()
        assert (t[n:] == 0).all()
        assert (t[: n - 1] != 7).all()
        if n < 3:
            assert t[n - 1] == 7


def test_encode_prompts_and_text_reward():
    class Tok:
        pad_token_id = 0

        def encode(self, t):
            return [int(c) for c in t]

        def decode(self, ids):
            return "".join(map(str, ids))

    ids, m = encode_prompts(Tok(), ["123", "9"])
    assert ids.tolist() == [[1, 2, 3], [0, 0, 9]] and m.tolist() == [[1, 1, 1], [0, 0, 1]]
    r = text_reward(Tok(), lambda p, c: float(c == "45" and p == "9"))
    assert r(torch.tensor([9]), [4, 5]) == 1.0
    Tok.pad_token_id = None
    with pytest.raises(ValueError):
        encode_prompts(Tok(), ["1"])


def test_trainer_with_hf_policy_and_padded_prompts_learns():
    pol = tiny()
    cfg = GRPOConfig(group_size=16, max_new_tokens=4, lr=3e-3, device="cpu", seed=0)

    def reward(p, c):
        return sum(t == 3 for t in c) / 4

    tr = GRPOTrainer(pol, reward, cfg, eos_id=None, pad_id=0)
    prompts = torch.tensor([[0, 1, 2], [4, 5, 6]])
    pm = torch.tensor([[0, 1, 1], [1, 1, 1]])
    hist = [tr.step(prompts, pm) for _ in range(40)]
    first = sum(h["reward_mean"] for h in hist[:3]) / 3
    last = sum(h["reward_mean"] for h in hist[-3:]) / 3
    assert first < 0.25 and last > first + 0.3, (first, last)


def test_trainer_with_kl_reference_on_hf():
    tr = GRPOTrainer(
        tiny(),
        lambda p, c: float(len(c) and c[0] == 3),
        GRPOConfig(group_size=8, max_new_tokens=3, beta=0.05, lr=3e-3, device="cpu"),
    )
    prompts = torch.tensor([[1, 2, 3]])
    h = [tr.step(prompts) for _ in range(5)]
    assert h[0]["kl"] == pytest.approx(0.0, abs=1e-5) and h[-1]["kl"] > 0
    assert tr.ref is not None and not any(p.requires_grad for p in tr.ref.parameters())


def test_mask_without_generate_tokens_rejected():
    import torch.nn as nn

    tr = GRPOTrainer(nn.Sequential(nn.Embedding(4, 4), nn.Linear(4, 4)), lambda p, c: 0.0, GRPOConfig(device="cpu"))
    with pytest.raises(ValueError):
        tr.sample(torch.tensor([[1, 2]]), torch.tensor([[1, 1]]))
