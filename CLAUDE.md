# AK-SWARM — architectural invariants

Distributed, self-improving SWE-bug-fixing and GPU-kernel-optimisation engine
(test-time search + verifiable-reward RL). Python 3.11+, Pydantic v2, Ray, Docker, PyTorch.

## Layout
- `swarm/core/`      Pydantic v2 schemas, task loading, hardware detection. No I/O side effects.
- `swarm/sandbox/`   Isolation drivers, kernel/SWE harness, profiler, anti-cheat, Ray eval pool.
- `swarm/search/`    (Phase 3) async LLM client, PUCT MCTS, Best-of-N.
- `swarm/rl/`        (Phase 4) rewards, rollouts, GRPO trainer.
- `swarm/telemetry/` (Phase 5) metrics DB, FastAPI, dashboard.
- `benchmarks/`      Kernel tasks (PyTorch reference + starter) and SWE repo fixtures.
- `src/akswarm/`     v0 components, kept and tested. `swarm.rl` deliberately reuses (does not copy)
                     `akswarm.rl.grpo` (loss, advantages, log-probs; gradient-checked in tests/test_grpo.py),
                     `akswarm.rl.hf_policy.HFPolicy` (KV-cached sampling, left-padding) and `akswarm.hardware`.
                     Change those only with their tests; nothing else in `swarm/` imports `akswarm`.

## Invariants (do not break)
1. All data crossing a process/actor/network boundary is a Pydantic v2 model (`swarm.core.schemas`).
2. Untrusted code (candidate kernels, model diffs) is NEVER executed in the orchestrator process.
   It runs only through an `IsolationDriver`. `LocalDriver` is dev-only and NOT a security boundary.
3. Anti-cheat runs before execution (AST/diff scan) and again inside the harness (clean-reference
   capture, fresh runtime-random inputs, input-mutation check, result nonce). Flags feed
   `RewardBreakdown.hack_penalty`. Flagged "high" severity ⇒ candidate is not executed.
4. Speedup is only defined when `correctness == 1.0` (`EvalResult.speedup`).
5. The orchestrator never blocks the event loop: sync work goes through Ray futures
   (`ray.wait`) or `asyncio.to_thread`.
6. CPU always works; CUDA/Triton are detected, never assumed. Unverified hardware paths are
   documented as such in README.md. Never report numbers that were not measured.
7. No stubs: every shipped function is complete. A capability that cannot be implemented
   honestly (e.g. Firecracker guest agent) is left out and documented, not faked.

## Commands
- Install (dev): `pip install -e ".[dev]" --no-build-isolation`
- Tests: `python -m pytest -q`  (markers: `docker`, `ray`, `gpu`)
- Docker sandbox image: `docker build -f docker/Dockerfile.sandbox -t akswarm-sandbox .`

## Coding standards
Strict typing (`mypy --strict` target), frozen models for messages, `from __future__ import annotations`,
structured logging (never `print` in library code), explicit timeouts on every subprocess,
every new rule/guardrail ships with a positive and a negative test.
