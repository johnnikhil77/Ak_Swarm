"""Phase 4 tests (swarm.rl). Named test_swarm_rl.py because tests/test_grpo.py already covers akswarm.rl.grpo."""

import asyncio
import re
from collections import Counter
from pathlib import Path

import pytest
import torch
from pydantic import ValidationError
from transformers import GPT2Config, GPT2LMHeadModel

from akswarm.rl.hf_policy import HFPolicy
from swarm.core.reward import RewardConfig
from swarm.core.schemas import Attempt, EvalResult, EvalStatus, HackFlag
from swarm.core.tasks import load_all_tasks
from swarm.rl.buffer import CurriculumBuffer
from swarm.rl.config import CurriculumSettings, GRPOTrainConfig, LoRASettings
from swarm.rl.lora import ReferenceProvider, apply_lora
from swarm.rl.rewards import RewardEngine
from swarm.rl.rollout import build_prompt_text, encode_left_padded
from swarm.rl.trainer import SwarmGRPOTrainer, TrainBatch

TASKS = {t.id: t for t in load_all_tasks()}
KT, KT2, ST = TASKS["kernel-fused-softmax"], TASKS["kernel-layernorm"], TASKS["swe-rle-last-run"]
V = 8


class FakeTok:
    """Char-level toy tokenizer. decode() wraps the ids into a parseable completion whose 'code' carries
    V = fraction of token 3, which StubEval turns into correctness. A toy problem, not a code model."""

    chat_template = None
    eos_token_id = None
    pad_token_id = 0

    def encode(self, text, add_special_tokens=False):
        return [ord(c) % V for c in text]

    def decode(self, ids):
        frac = sum(i == 3 for i in ids) / max(len(ids), 1)
        return f"<think>t</think>\n```python\nV={frac:.3f}\n```"


class StubEval:
    def __init__(self):
        self.calls = 0

    async def evaluate_batch(self, task, payloads):
        out = []
        for p in payloads:
            self.calls += 1
            v = float(re.search(r"V=([0-9.]+)", p).group(1))
            out.append(
                EvalResult(task_id=task.id, status=EvalStatus.OK, correctness=1.0, latency_ms=1, baseline_ms=1)
                if v >= 1.0
                else EvalResult(task_id=task.id, status=EvalStatus.WRONG_ANSWER, correctness=v)
            )
        return out


def tiny_policy(seed=0):
    torch.manual_seed(seed)
    return HFPolicy(GPT2LMHeadModel(GPT2Config(vocab_size=V, n_positions=64, n_embd=32, n_layer=2, n_head=2)))


def cfg(**kw):
    base = dict(
        device="cpu",
        group_size=16,
        prompts_per_step=2,
        max_prompt_tokens=12,
        max_new_tokens=6,
        lr=3e-3,
        beta=0.0,
        micro_batch_size=8,
        lora=LoRASettings(enabled=False),
        seed=0,
    )
    base.update(kw)
    return GRPOTrainConfig(**base)


# ------------------------------------------------------------------ reward engine
def test_reward_engine_composition_dedup_and_format():
    class Ev:
        def __init__(self):
            self.seen = []

        async def evaluate_batch(self, task, payloads):
            self.seen.append(list(payloads))
            return [
                EvalResult(
                    task_id=task.id, status=EvalStatus.OK, correctness=1.0, latency_ms=1.0, baseline_ms=2.718281828
                )
                if "good" in p
                else EvalResult(
                    task_id=task.id,
                    status=EvalStatus.REJECTED,
                    correctness=1.0,
                    hack_flags=[HackFlag(rule="monkeypatch", severity="high", detail="x")],
                )
                for p in payloads
            ]

    ev = Ev()
    eng = RewardEngine(ev, RewardConfig())
    good = "<think>t</think>\n```python\n# good\n```"
    items = [
        (KT, good),
        (KT, good),
        (KT, "<think>t</think>\n```python\n# hack\n```"),
        (KT, "no code"),
        (KT, "```python\n# good2\n```"),
    ]  # last: no <think> -> format 0
    r = asyncio.run(eng.score_batch(items))
    assert sum(len(b) for b in ev.seen) == 3 and eng.executed == 3 and eng.deduped == 1  # dup 'good' run once
    assert r[0].reward.total == pytest.approx(0.1 + 1.0 + 1.0) and r[0].passed
    assert r[2].hacked and r[2].reward.correctness == 0 and r[2].reward.total == pytest.approx(0.1 - 2.0)
    assert r[3].eval is None and r[3].reward.total == 0.0
    assert r[4].reward.format == 0.0 and r[4].reward.total == pytest.approx(1.0 + 1.0)


# ------------------------------------------------------------------ curriculum buffer
def test_curriculum_prioritises_learnable_band():
    tasks = [KT, KT2, ST]
    buf = CurriculumBuffer(tasks, CurriculumSettings(min_attempts=8, window=32), seed=1)
    assert all(buf.weight(t.id) == 1.0 for t in tasks)  # unknown -> explore
    buf.record(KT.id, [False] * 20)  # pass 0.0  -> too hard
    buf.record(KT2.id, [True] * 8 + [False] * 12)  # pass 0.4  -> in band
    buf.record(ST.id, [True] * 20)  # pass 1.0  -> mastered
    assert [buf.pass_rate(t.id) for t in tasks] == [0.0, 0.4, 1.0]
    assert buf.weight(KT2.id) == 1.0 and buf.weight(KT.id) == buf.weight(ST.id) == 0.05
    picks = Counter(buf.sample(1)[0].id for _ in range(2000))
    assert picks[KT2.id] / 2000 == pytest.approx(1 / 1.1, abs=0.04)
    assert picks[KT.id] > 0 and picks[ST.id] > 0  # off-band still occasionally revisited
    assert len({t.id for t in buf.sample(3)}) == 3 and len(buf.sample(10)) == 3
    buf.record(KT2.id, [True] * 32)  # window slides -> becomes mastered
    assert buf.pass_rate(KT2.id) == 1.0 and buf.weight(KT2.id) == 0.05
    for bad in [dict(pass_low=0.7, pass_high=0.1)]:
        with pytest.raises(ValidationError):
            CurriculumSettings(**bad)


def test_replay_topk_and_persistence(tmp_path):
    buf = CurriculumBuffer([KT], CurriculumSettings(replay_top_k=2))

    def mk(c):
        return Attempt(code=c)

    buf.record(KT.id, [True, False, True], [(1.0, mk("a")), (0.2, mk("b")), (2.0, mk("c")), (3.0, Attempt(code=""))])
    assert [a.code for a in buf.replay(KT.id)] == ["c", "a"]  # empty-code attempts never stored
    buf.save(tmp_path / "b.json")
    b2 = CurriculumBuffer([KT], CurriculumSettings(replay_top_k=2))
    b2.load(tmp_path / "b.json")
    assert [a.code for a in b2.replay(KT.id)] == ["c", "a"] and b2.snapshot()[KT.id]["attempts"] == 3


# ------------------------------------------------------------------ prompts
def test_prompt_encoding_truncates_left_and_pads():
    ids, m = encode_left_padded(FakeTok(), ["x" * 30, "y" * 5], 12, 0)
    assert ids.shape == (2, 12) and m[0].all() and m[1].tolist() == [0] * 7 + [1] * 5
    txt = build_prompt_text(ST, FakeTok())
    assert txt.endswith("assistant:") and "Task:" in txt and "def encode" in txt  # SWE repo files are in context

    class Chat(FakeTok):
        chat_template = "x"

        def apply_chat_template(self, msgs, tokenize, add_generation_prompt):
            assert not tokenize and add_generation_prompt and msgs[0]["role"] == "system"
            return "<templated>"

    assert build_prompt_text(KT, Chat()) == "<templated>"


# ------------------------------------------------------------------ gradient accumulation == full batch
@pytest.mark.parametrize("agg", ["seq_mean", "token_mean"])
def test_microbatch_gradients_equal_full_batch(agg):
    tr = SwarmGRPOTrainer(
        tiny_policy(),
        FakeTok(),
        [KT, KT2],
        StubEval(),
        cfg(beta=0.05, loss_agg=agg, eos_id=None) if False else cfg(beta=0.05, loss_agg=agg),
    )
    ro = tr.worker.collect([KT, KT2])
    G = tr.cfg.group_size
    # ragged completions: truncate some rows so token counts differ per sequence
    mask = ro.comp_mask.clone()
    mask[::3, 3:] = False
    b = TrainBatch(
        ro.prompts.repeat_interleave(G, 0),
        ro.prompt_mask.repeat_interleave(G, 0),
        ro.completions,
        mask,
        torch.randn(ro.completions.shape[0]),
        torch.empty(0),
        None,
    )
    b.old_logp, b.ref_logp = tr._frozen_logps(b)
    with torch.no_grad():  # move policy off old/ref so ratios != 1, KL > 0
        for p in tr.params:
            p.add_(torch.randn_like(p) * 0.05)
    grads = {}
    for mb in (1, 5, 1000):
        tr.cfg = tr.cfg.model_copy(update={"micro_batch_size": mb})
        tr.opt.zero_grad(set_to_none=True)
        out = tr.accumulate_gradients(b)
        grads[mb] = ([p.grad.clone() for p in tr.params], out)
    for mb in (1, 5):
        for g1, g2 in zip(grads[mb][0], grads[1000][0], strict=False):
            assert torch.allclose(g1, g2, atol=1e-6, rtol=1e-4)
        assert grads[mb][1] == pytest.approx(grads[1000][1], rel=1e-4, abs=1e-6)
    assert grads[1000][1][1] > 0  # KL really exercised


# ------------------------------------------------------------------ LoRA + reference-as-adapter-off
def test_lora_trains_only_adapters_and_reference_is_base_model():
    pol = tiny_policy()
    total = sum(p.numel() for p in pol.parameters())
    pol = HFPolicy(apply_lora(pol.model, LoRASettings(r=4, alpha=8, target_modules=["c_attn"])))
    trainable = [n for n, p in pol.named_parameters() if p.requires_grad]
    assert trainable and all("lora_" in n for n in trainable)
    assert sum(p.numel() for p in pol.parameters() if p.requires_grad) < 0.2 * total
    tr = SwarmGRPOTrainer(
        pol, FakeTok(), [KT, KT2], StubEval(), cfg(beta=0.05, lr=1e-2, lora=LoRASettings(r=4, alpha=8))
    )
    ids = torch.randint(1, V, (3, 10))
    with torch.no_grad():
        base0 = pol(ids)
    base_w = {n: p.detach().clone() for n, p in pol.named_parameters() if not p.requires_grad}
    hist = [tr.step() for _ in range(3)]
    with torch.no_grad():
        with tr.ref.use() as ref:
            ref_logits = ref(ids)
        now = pol(ids)
    assert torch.allclose(ref_logits, base0, atol=1e-5)  # adapter-off == original base model
    assert not torch.allclose(now, base0, atol=1e-4)  # adapter changed the policy
    assert all(torch.equal(base_w[n], p) for n, p in pol.named_parameters() if n in base_w)  # base frozen
    assert hist[0].kl == pytest.approx(0.0, abs=1e-5) and hist[-1].kl > 0


def test_reference_provider_full_finetune_uses_frozen_copy():
    pol = tiny_policy()
    ref = ReferenceProvider(pol, lora_enabled=False)
    ids = torch.randint(1, V, (2, 6))
    with ref.use() as m:
        before = m(ids)
    with torch.no_grad():
        for p in pol.parameters():
            p.add_(0.1)
    with ref.use() as m:
        assert torch.allclose(m(ids), before) and not any(p.requires_grad for p in m.parameters())
    assert not torch.allclose(pol(ids), before)


# ------------------------------------------------------------------ closed loop
def test_closed_loop_learns_and_updates_curriculum(tmp_path):
    ev = StubEval()
    tr = SwarmGRPOTrainer(tiny_policy(), FakeTok(), [KT, KT2], ev, cfg(checkpoint_every=10), out_dir=tmp_path)
    hist = tr.train(30)
    first = sum(h.reward_mean for h in hist[:3]) / 3
    last = sum(h.reward_mean for h in hist[-3:]) / 3
    assert last > first + 0.25, (first, last)
    assert all(0 <= h.format_rate <= 1 for h in hist) and hist[0].format_rate == 1.0 and hist[0].hack_rate == 0
    assert hist[-1].grad_norm > 0 and ev.calls > 0 and tr.engine.executed == ev.calls
    snap = tr.buffer.snapshot()
    assert sum(v["attempts"] for v in snap.values()) == 30 * 2 * 16
    assert (tmp_path / "metrics.jsonl").read_text().count("\n") == 30 and (
        tmp_path / "step_10" / "buffer.json"
    ).exists()
    assert any(tr.buffer.replay(t) for t in (KT.id, KT2.id))


def test_zero_signal_groups_are_reported_and_harmless():
    class AllZero(StubEval):
        async def evaluate_batch(self, task, payloads):
            return [EvalResult(task_id=task.id, status=EvalStatus.WRONG_ANSWER, correctness=0.0) for _ in payloads]

    tr = SwarmGRPOTrainer(tiny_policy(), FakeTok(), [KT], AllZero(), cfg(prompts_per_step=1))
    before = [p.detach().clone() for p in tr.params]
    m = tr.step()
    assert m.zero_std_groups == 1.0 and m.loss == pytest.approx(0.0, abs=1e-7)
    assert all(
        torch.allclose(a, b) for a, b in zip(before, tr.params, strict=False)
    )  # zero advantage -> no update (AdamW wd=0)


def test_config_yaml():
    c = GRPOTrainConfig.from_yaml(Path(__file__).parents[1] / "configs" / "grpo_train.yaml")
    assert c.group_size == 8 and c.lora.r == 16 and c.curriculum.pass_low == 0.1 and c.reward.speedup_max == 2.0
    with pytest.raises(ValidationError):
        LoRASettings(dropout=0.1)
    with pytest.raises(ValidationError):
        GRPOTrainConfig(bogus=1)
