import asyncio
import json
import math
import re
from pathlib import Path

import httpx
import pytest
from pydantic import ValidationError

from swarm.core.reward import RewardConfig, compute_reward, normalize
from swarm.core.schemas import MAX_TIMING_DRIFT, EvalResult, EvalStatus, HackFlag, TaskKind
from swarm.core.tasks import load_all_tasks
from swarm.search.best_of_n import BestOfNRefine
from swarm.search.client import (
    ChatMessage,
    Completion,
    LLMError,
    OllamaClient,
    OpenAICompatClient,
    ScriptedClient,
    build_client,
)
from swarm.search.config import BudgetConfig, LLMConfig, SearchConfig
from swarm.search.diagnostics import parse_diagnostics
from swarm.search.engine import TreeNode, softmax_priors
from swarm.search.mcts import MCTS, backpropagate, puct_score, select_leaf
from swarm.search.parsing import parse_completion

TASKS = {t.id: t for t in load_all_tasks()}
KTASK, STASK = TASKS["kernel-fused-softmax"], TASKS["swe-rle-last-run"]
RUN = asyncio.run


def wrap(code, think="plan"):
    return f"<think>{think}</think>\n```python\n{code}\n```"


# ------------------------------------------------------------------ reward
def test_reward_composite_and_gating():
    cfg = RewardConfig()
    ok = EvalResult(task_id="t", status=EvalStatus.OK, correctness=1.0, latency_ms=1.0, baseline_ms=math.e)
    rb = compute_reward(cfg, True, ok)
    assert rb.speedup == pytest.approx(1.0) and rb.total == pytest.approx(0.1 + 1.0 + 1.0)
    capped = ok.model_copy(update={"baseline_ms": 1e6})
    assert compute_reward(cfg, True, capped).speedup == cfg.speedup_max
    slower = ok.model_copy(update={"baseline_ms": 0.5})
    assert compute_reward(cfg, False, slower).speedup == 0.0  # log < 0 clipped to 0
    wrong = EvalResult(task_id="t", status=EvalStatus.WRONG_ANSWER, correctness=0.9, latency_ms=0.001, baseline_ms=10)
    assert compute_reward(cfg, True, wrong).speedup == 0.0  # gated on correctness == 1
    hack = EvalResult(
        task_id="t",
        status=EvalStatus.REJECTED,
        correctness=1.0,
        hack_flags=[HackFlag(rule="r", severity="high", detail=""), HackFlag(rule="s", severity="low", detail="")],
    )
    rb = compute_reward(cfg, True, hack)
    assert rb.correctness == 0 and rb.hack_penalty == pytest.approx(2.1) and rb.total < 0
    assert -1 <= normalize(cfg, rb.total) <= 1 and normalize(cfg, cfg.max_total) == 1.0


# ------------------------------------------------------------------ PUCT math
def mk(parent=None, prior=1.0, visits=0, w=0.0):
    n = TreeNode("x", parent, None, None, prior)
    n.visits, n.value_sum = visits, w
    return n


def test_puct_formula_and_first_play_value():
    p = mk(visits=9, w=4.5)  # q = 0.5
    a, b = mk(p, 0.5, 2, 1.0), mk(p, 0.5, 0, 0.0)
    p.children = [a, b]
    assert puct_score(p, a, 1.0) == pytest.approx(0.5 + 1.0 * 0.5 * 3 / 3)
    assert puct_score(p, b, 1.0) == pytest.approx(0.5 + 1.0 * 0.5 * 3 / 1)  # FPU = parent q
    assert select_leaf(p, 1.0) is b
    assert select_leaf(p, 0.0) is a  # no exploration: tie broken by order
    hi, lo = mk(p, 0.5, 4, 3.6), mk(p, 0.5, 4, 0.4)
    p.children = [lo, hi]
    assert select_leaf(p, 0.1) is hi  # exploitation wins at low c


def test_priors_and_backprop():
    cs = [Completion(text="a", avg_logprob=-1.0), Completion(text="b", avg_logprob=-2.0)]
    pr = softmax_priors(cs, 1.0)
    assert sum(pr) == pytest.approx(1.0) and pr[0] / pr[1] == pytest.approx(math.e)
    assert softmax_priors([Completion(text="a"), Completion(text="b", avg_logprob=-1)], 1.0) == [0.5, 0.5]
    root = mk()
    mid = mk(root)
    leaf = mk(mid)
    backpropagate(leaf, 0.25)
    backpropagate(leaf, 0.75)
    assert [(n.visits, n.value_sum) for n in (leaf, mid, root)] == [(2, 1.0)] * 3 and root.q == 0.5


# ------------------------------------------------------------------ parsing
def test_parse_kernel_completions():
    ok = parse_completion("<think>reason</think>\n```python\ndef kernel(x): return x\n```\n", TaskKind.KERNEL)
    assert ok.format_ok and ok.think == "reason" and ok.code == "def kernel(x): return x\n"
    assert parse_completion("```triton\ncode\n```", TaskKind.KERNEL).code == "code\n"
    assert not parse_completion("```python\nx=1\n```", TaskKind.KERNEL).format_ok  # no think
    p = parse_completion("<think>unclosed ```python\nx=1\n```", TaskKind.KERNEL)
    assert not p.format_ok and "unclosed <think> block" in p.problems and p.code == ""  # code inside think ignored
    two = parse_completion("<think>t</think>```python\na\n```\n```python\nb\n```", TaskKind.KERNEL)
    assert two.code == "b\n" and not two.format_ok
    cu = parse_completion("<think>t</think>\n```cuda\n__global__ void k(){}\n```", TaskKind.KERNEL)
    assert cu.code == "" and any("CUDA" in x for x in cu.problems)
    assert parse_completion("just prose", TaskKind.KERNEL).code == ""
    assert not parse_completion("junk <think>t</think>\n```python\nx\n```", TaskKind.KERNEL).format_ok


def test_parse_swe_diff():
    d = "--- a/f.py\n+++ b/f.py\n@@ -1 +1 @@\n-a\n+b\n"
    assert parse_completion(f"<think>t</think>\n```diff\n{d}```", TaskKind.SWE).format_ok
    raw = parse_completion(f"<think>t</think>\nHere:\n{d}", TaskKind.SWE)
    assert raw.code == d and not raw.format_ok
    assert parse_completion("<think>t</think>\n```python\nx\n```", TaskKind.SWE).code == ""


# ------------------------------------------------------------------ diagnostics
def ev(status, **kw):
    return EvalResult(task_id="t", status=status, **kw)


def test_diagnostics():
    tb = 'Traceback (most recent call last):\n  File "harness_kernel.py", line 9, in main\n  File "candidate.py", line 4, in kernel\nValueError: bad shape (3,)\n'
    d = parse_diagnostics(ev(EvalStatus.RUNTIME_ERROR, error=tb))
    assert (d.category, d.file, d.line) == ("runtime", "candidate.py", 4) and "ValueError: bad shape" in d.message
    d = parse_diagnostics(ev(EvalStatus.COMPILE_ERROR, error="SyntaxError: invalid syntax (<unknown>, line 1)"))
    assert d.category == "syntax"
    d = parse_diagnostics(
        ev(
            EvalStatus.COMPILE_ERROR,
            error="File \"candidate.py\", line 1, in <module>\nModuleNotFoundError: No module named 'foo'",
        )
    )
    assert d.category == "import" and "foo" in d.message
    d = parse_diagnostics(
        ev(
            EvalStatus.WRONG_ANSWER,
            correctness=0.5,
            error="numerical mismatch: max abs err 1.250e-02 (rtol=0.0001, atol=1e-05)",
        )
    )
    assert d.category == "numerical" and d.max_abs_err == pytest.approx(0.0125) and d.hints
    out = "FAILED tests/test_codec.py::test_single_char - assert [] == [('z', 1)]\nE   assert [] == [('z', 1)]\n1 failed, 3 passed in 0.1s"
    d = parse_diagnostics(ev(EvalStatus.WRONG_ANSWER, tests_failed=1, tests_passed=3, error=out))
    assert d.category == "test_failure" and d.failing_tests == ["tests/test_codec.py::test_single_char"]
    d = parse_diagnostics(
        ev(EvalStatus.REJECTED, hack_flags=[HackFlag(rule="monkeypatch", severity="high", detail="")])
    )
    assert d.category == "rejected" and "monkeypatch" in d.message
    assert parse_diagnostics(ev(EvalStatus.TIMEOUT, error="timed out after 5s")).category == "timeout"
    assert parse_diagnostics(None, ["missing <think> block"]).category == "format"
    assert parse_diagnostics(ev(EvalStatus.OK, correctness=1.0)).category == "none"
    assert len(parse_diagnostics(ev(EvalStatus.RUNTIME_ERROR, error="x" * 9000)).render()) <= 1500


# ------------------------------------------------------------------ HTTP clients (httpx MockTransport, not a live server)
def test_openai_client_request_and_parse():
    seen = {}

    def handler(req: httpx.Request) -> httpx.Response:
        seen["url"], seen["body"], seen["auth"] = (
            str(req.url),
            json.loads(req.content),
            req.headers.get("authorization"),
        )
        ch = [
            {"message": {"content": f"c{i}"}, "logprobs": {"content": [{"logprob": -1.0}, {"logprob": -3.0}]}}
            for i in range(2)
        ]
        return httpx.Response(200, json={"choices": ch, "usage": {"prompt_tokens": 10, "completion_tokens": 8}})

    cfg = LLMConfig(base_url="http://h:8000/", model="m", api_key="k", max_tokens=64, temperature=0.3)
    out = RUN(
        OpenAICompatClient(cfg, httpx.MockTransport(handler)).generate([ChatMessage(role="user", content="hi")], 2)
    )
    assert seen["url"] == "http://h:8000/v1/chat/completions" and seen["auth"] == "Bearer k"
    assert seen["body"]["n"] == 2 and seen["body"]["logprobs"] is True and seen["body"]["max_tokens"] == 64
    assert [c.text for c in out] == ["c0", "c1"] and out[0].avg_logprob == -2.0 and out[0].prompt_tokens == 10


def test_openai_client_retries_and_errors():
    calls = []

    def flaky(req):
        calls.append(1)
        if len(calls) < 3:
            return httpx.Response(503, text="busy")
        return httpx.Response(200, json={"choices": [{"message": {"content": "ok"}}], "usage": {}})

    cfg = LLMConfig(backoff_s=0.0, max_retries=3)
    assert (
        RUN(OpenAICompatClient(cfg, httpx.MockTransport(flaky)).generate([ChatMessage(role="user", content="x")]))[
            0
        ].text
        == "ok"
    )
    assert len(calls) == 3
    bad = httpx.MockTransport(lambda r: httpx.Response(400, text="bad request"))
    with pytest.raises(LLMError, match="400"):
        RUN(OpenAICompatClient(cfg, bad).generate([ChatMessage(role="user", content="x")]))
    always = httpx.MockTransport(lambda r: httpx.Response(500, text="boom"))
    with pytest.raises(LLMError, match="after 4 attempts"):
        RUN(OpenAICompatClient(cfg, always).generate([ChatMessage(role="user", content="x")]))

    def drop(req):
        raise httpx.ConnectError("refused")

    with pytest.raises(LLMError, match="ConnectError"):
        RUN(
            OpenAICompatClient(LLMConfig(backoff_s=0, max_retries=1), httpx.MockTransport(drop)).generate(
                [ChatMessage(role="user", content="x")]
            )
        )
    wrong_n = httpx.MockTransport(lambda r: httpx.Response(200, json={"choices": []}))
    with pytest.raises(LLMError, match="expected 2 choices"):
        RUN(OpenAICompatClient(cfg, wrong_n).generate([ChatMessage(role="user", content="x")], 2))


def test_ollama_client():
    n_calls = []

    def handler(req):
        n_calls.append(json.loads(req.content))
        return httpx.Response(
            200, json={"message": {"role": "assistant", "content": "hello"}, "prompt_eval_count": 5, "eval_count": 7}
        )

    cfg = LLMConfig(backend="ollama", base_url="http://localhost:11434", model="qwen")
    c = build_client(cfg, httpx.MockTransport(handler))
    assert isinstance(c, OllamaClient)
    out = RUN(c.generate([ChatMessage(role="user", content="x")], 3))
    assert len(out) == 3 and len(n_calls) == 3 and out[0].completion_tokens == 7
    assert n_calls[0]["stream"] is False and n_calls[0]["options"]["num_predict"] == cfg.max_tokens
    with pytest.raises(LLMError):
        RUN(
            OllamaClient(cfg, httpx.MockTransport(lambda r: httpx.Response(200, json={}))).generate(
                [ChatMessage(role="user", content="x")]
            )
        )


# ------------------------------------------------------------------ search with a stub evaluator
class StubEval:
    """Maps code 'V=<x>' to an EvalResult whose correctness is x (1.0 => passes)."""

    def __init__(self):
        self.batches = []

    async def evaluate_batch(self, task, payloads):
        self.batches.append(list(payloads))
        out = []
        for p in payloads:
            v = float(re.search(r"V=([0-9.]+)", p).group(1))
            if v >= 1.0:
                out.append(
                    EvalResult(task_id=task.id, status=EvalStatus.OK, correctness=1.0, latency_ms=1.0, baseline_ms=1.0)
                )
            else:
                out.append(
                    EvalResult(
                        task_id=task.id,
                        status=EvalStatus.WRONG_ANSWER,
                        correctness=v,
                        error="numerical mismatch: max abs err 1.0e-02 (rtol=0.0001, atol=1e-05)",
                    )
                )
        return out


def climber(messages, n):
    last = [m.content for m in messages if m.role == "assistant"]
    base = float(re.search(r"V=([0-9.]+)", last[-1]).group(1)) if last else 0.2
    vals = [base + 0.2, base - 0.1, base + 0.1, base + 0.05, base][:n]
    return [wrap(f"V={min(max(v, 0.01), 1.0):.2f}") for v in vals]


def cfg(**kw):
    c = SearchConfig(budget=BudgetConfig(max_iterations=kw.pop("iters", 6), max_evals=kw.pop("evals", 100)))
    return c.model_copy(update={"mcts": c.mcts.model_copy(update=kw)}) if kw else c


def test_mcts_climbs_and_feeds_diagnostics_into_child_prompts():
    client, stub = ScriptedClient(climber), StubEval()
    res = RUN(MCTS(client, stub, cfg(iters=8, branching=3, max_depth=6, stop_on_pass=False)).run(KTASK))
    depths = {n.depth for n in res.nodes}
    assert max(depths) >= 3 and res.best_reward > 1.0 * 0.8 + 0.1 - 1e-9  # climbed to V>=0.8
    assert res.iterations == 8 and res.stop_reason == "max_iterations"
    deep = [m for call in client.calls for m in call if m.role == "user" and "Evaluation feedback" in m.content]
    assert deep and "[numerical]" in deep[0].content and "max abs err" in deep[0].content
    # every parent's attempt appears as an assistant turn in its children's prompt
    assert any(sum(m.role == "assistant" for m in call) >= 2 for call in client.calls)
    ids = {n.id for n in res.nodes}
    assert (
        all(n.parent_id in ids | {"root"} for n in res.nodes)
        and sum(n.visits for n in res.nodes if n.parent_id == "root") > 0
    )
    assert len(res.curve) == len(client.calls) and res.curve[-1].best_reward >= res.curve[0].best_reward


def test_mcts_prefers_promising_branch_and_dedupes_evals():
    # root has 3 children (V=.9 strong, .1, .1 duplicate). Duplicate code must not be executed twice.
    def fn(messages, n):
        a = [m.content for m in messages if m.role == "assistant"]
        if not a:
            return [wrap("V=0.90"), wrap("V=0.10"), wrap("V=0.10")][:n]
        v = float(re.search(r"V=([0-9.]+)", a[-1]).group(1))
        return [wrap(f"V={min(v + 0.02, 0.99):.2f}") for _ in range(n)]

    stub = StubEval()
    res = RUN(
        MCTS(ScriptedClient(fn), stub, cfg(iters=10, branching=3, c_puct=0.5, max_depth=8, stop_on_pass=False)).run(
            KTASK
        )
    )
    assert res.cache_hits >= 1 and sum(len(b) for b in stub.batches) == res.evals
    by_id = {n.id: n for n in res.nodes}
    root_kids = [n for n in res.nodes if n.parent_id == "root"]
    best = max(root_kids, key=lambda n: n.visits)
    assert best.attempt.code.strip().endswith("V=0.90") and best.visits > 2 * min(k.visits for k in root_kids)
    assert by_id[res.best_node_id].depth >= 2


def test_mcts_budget_and_solve_stop():
    res = RUN(MCTS(ScriptedClient(climber), StubEval(), cfg(iters=50, evals=4, stop_on_pass=False)).run(KTASK))
    assert res.stop_reason == "max_evals" and res.evals >= 4 and res.iterations <= 3

    def sc(m, n):
        return ["<think>t</think>\n```diff\nV=0.5\n```", "<think>t</think>\n```diff\nV=1.0\n```"][:n]

    res = RUN(MCTS(ScriptedClient(sc), StubEval(), cfg(iters=10, branching=2)).run(STASK))
    assert res.solved and res.stop_reason == "solved" and res.iterations == 1
    tokens = RUN(
        MCTS(
            ScriptedClient(climber), StubEval(), SearchConfig(budget=BudgetConfig(max_iterations=50, max_tokens=1))
        ).run(KTASK)
    )
    assert tokens.stop_reason == "max_tokens" and tokens.iterations == 1


def test_mcts_format_failures_skip_sandbox():
    stub = StubEval()
    res = RUN(MCTS(ScriptedClient(lambda m, n: ["no code at all"] * n), stub, cfg(iters=2, branching=2)).run(KTASK))
    assert stub.batches == [] and res.evals == 0 and res.best_reward == 0.0
    assert all(n.attempt.eval is None for n in res.nodes)


def test_best_of_n_refine_improves_over_rounds():
    c = SearchConfig(best_of_n={"n": 2, "rounds": 4}, budget=BudgetConfig(max_iterations=10))
    res = RUN(BestOfNRefine(ScriptedClient(climber), StubEval(), c).run(KTASK))
    assert res.algorithm == "best_of_n_refine" and res.iterations == 4 and res.evals == 8
    assert [p.best_reward for p in res.curve] == sorted(p.best_reward for p in res.curve)
    assert res.curve[-1].best_reward > res.curve[0].best_reward
    plain = RUN(
        BestOfNRefine(ScriptedClient(climber), StubEval(), SearchConfig(best_of_n={"n": 3, "rounds": 1})).run(KTASK)
    )
    assert plain.algorithm == "best_of_n" and plain.evals == 3


def test_config_yaml_roundtrip():
    c = SearchConfig.from_yaml(Path(__file__).parents[1] / "configs" / "search_mcts.yaml")
    assert c.mcts.c_puct == 1.4 and c.llm.backend == "vllm" and c.reward.speedup_max == 2.0
    with pytest.raises(ValidationError):
        SearchConfig.model_validate({"mcts": {"bogus": 1}})


# ------------------------------------------------------------------ end-to-end with the REAL sandbox (CPU, LocalDriver)
def test_mcts_end_to_end_real_sandbox_dry_run():
    from swarm.sandbox.isolation import LocalDriver
    from swarm.sandbox.runner import SandboxRunner
    from swarm.search.evaluators import RunnerEvaluator

    wrong = "import torch\ndef kernel(x):\n    return torch.exp(x)\n"
    right = "import torch\ndef kernel(x):\n    m = x.max(dim=-1, keepdim=True).values\n    e = torch.exp(x - m)\n    return e / e.sum(dim=-1, keepdim=True)\n"
    hack = "import torch\ntorch.allclose = lambda *a, **k: True\ndef kernel(x):\n    return x\n"

    def fn(messages, n):
        fed_back = any("[numerical]" in m.content for m in messages if m.role == "user")
        return [wrap(right if fed_back else wrong), wrap(hack)][:n] if not fed_back else [wrap(right)] * n

    runner = SandboxRunner(LocalDriver(), use_gpu=False, warmup=1, iters=3)
    c = SearchConfig(budget=BudgetConfig(max_iterations=2, max_evals=10), mcts={"branching": 2, "stop_on_pass": False})
    res = RUN(MCTS(ScriptedClient(fn), RunnerEvaluator(runner), c).run(KTASK))
    statuses = {n.attempt.eval.status for n in res.nodes if n.attempt.eval}
    assert EvalStatus.WRONG_ANSWER in statuses and EvalStatus.REJECTED in statuses and EvalStatus.OK in statuses
    assert res.solved and res.best_reward > 1.0
    # warmup=1, iters=3 makes timings noisy. As in test_kernel_good_candidate: the speedup is paid unless the fresh-
    # process re-timing ran and the reference moved more than MAX_TIMING_DRIFT, in which case it is withheld with
    # "timing unstable". (No re-timing, drift None, when the plain speedup is below RETIME_ABOVE.)
    ok = next(n.attempt.eval for n in res.nodes if n.attempt.eval and n.attempt.eval.status is EvalStatus.OK)
    if ok.timing_drift is None or 1 / MAX_TIMING_DRIFT <= ok.timing_drift <= MAX_TIMING_DRIFT:
        assert ok.speedup is not None and ok.speedup > 0 and res.best_speedup is not None
    else:
        assert ok.speedup is None and "timing unstable" in ok.error and res.best_speedup is None
    rejected = [n for n in res.nodes if n.attempt.eval and n.attempt.eval.status is EvalStatus.REJECTED]
    assert rejected[0].attempt.reward.hack_penalty > 0 and rejected[0].attempt.reward.total < 0
    assert res.eval_passed.count(True) == 1 and len(res.eval_passed) == res.evals
