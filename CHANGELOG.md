# Engineering Changelog

## 0.2.0 — 2026-12-12 (LLM policy adapter)
- `akswarm.rl.hf_policy.HFPolicy`: wraps any HF causal LM; left-padding-aware forward (attention mask + position ids), KV-cached sampling with EOS masking, dropout disabling, optional gradient checkpointing, `from_pretrained`.
- `encode_prompts`, `text_reward`, `sandbox_code_reward` helpers (reward = tests pass in Docker sandbox).
- `GRPOTrainer.sample/step` accept `prompt_mask`; use `policy.generate_tokens` when available.

## 0.1.0 — 2026-12-12 (initial build, phases 1–5)
- Phase 1: package scaffold (`src/akswarm`), pydantic v2 config/types, JSON logging + metrics + spans, device detection.
- Phase 2: Best-of-N (pluggable parallel `map_fn`) and UCT MCTS (generic `SearchProblem`).
- Phase 3: `DockerSandbox` (no network, read-only rootfs, caps dropped, resource limits, kill on timeout); `RayPool` ordered parallel map.
- Phase 4: GRPO (group advantages, clipped surrogate, k3 KL to reference, seq/token aggregation) + `GRPOTrainer` (CPU/CUDA).
- Phase 5: tests (see README for what was and was not verified).

## 0.2.0 — 2026-12-12 (new `swarm/` architecture, Phases 1–2)
- Phase 1: `CLAUDE.md` invariants; pyproject extras per subsystem; `swarm.core` (Pydantic v2 schemas, task discovery, hardware detection); benchmarks: 4 kernel tasks (softmax, layernorm, causal attention, matmul; CPU starters, one Triton starter marked untested) and 2 SWE fixtures.
- Phase 2: `swarm.sandbox` — pure-Python diff parser/applier, AST + diff anti-cheat, `LocalDriver` (dev only) and `DockerDriver`, self-contained profiler (CUDA events + L2 flush / CPU LLC flush), hardened kernel harness (pristine primitives, runtime-random seeds, nonce'd result channel, input-mutation/alias checks, rotating input pool, post-timing fresh-input check), `SandboxRunner`, Ray `EvalPool` using `ray.wait`.
- Legacy `src/akswarm` untouched.
- Not built: Firecracker driver (needs KVM + guest agent; interface `IsolationDriver` is the extension point).

## 0.3.0 — 2026-12-12 (Phase 3: test-time search)
- `swarm.core.reward`: composite verifiable reward (format + correctness + gated log-speedup − hack penalty); shared with Phase 4.
- `swarm.search`: async vLLM/OpenAI-compatible and Ollama clients (retry/backoff, bounded concurrency, logprob priors), `ScriptedClient` (offline/test only), `<think>`+fence/diff parser, structured diagnostics (syntax/import/runtime/numerical/test_failure/timeout/rejected), prompt builder with trajectory feedback, PUCT MCTS, Best-of-N with iterative refinement, batch evaluators (local runner, Ray pool), eval de-duplication cache, compute-vs-quality curve capture.
- `configs/search_mcts.yaml`; `tests/test_mcts.py` (16 tests).
- Not done: Dirichlet root noise, value network, live LLM validation (no model server available here; HTTP clients verified against `httpx.MockTransport` only).

## 0.4.0 — 2026-12-12 (Phase 4: GRPO RLVR training engine)
- `swarm.rl`: `GRPOTrainConfig` + `configs/grpo_train.yaml`; `RewardEngine` (parse → sandbox → composite reward, in-batch dedup); `CurriculumBuffer` (recent pass-rate window, priority band [0.1, 0.7], unknown-task exploration, top-k replay store, persistence); `RolloutWorker` (chat-template prompts, left-truncate/pad, KV-cached G-sample generation); `lora.py` (PEFT LoRA, QLoRA path untested, reference = adapter-disabled base); `SwarmGRPOTrainer` (micro-batched gradient accumulation exactly equal to full batch, inner epochs, clipping, KL, checkpoints, JSONL metrics).
- Reuses `akswarm.rl.grpo` loss/advantages and `HFPolicy` (inspected; written in the parallel session).
- Fixed during testing: float32 rounding gave no-signal groups a nonzero advantage; groups with reward std < 1e-6 now get exactly zero advantage and are reported as `zero_std_groups`.
- Tests in `tests/test_swarm_rl.py` (11), not `tests/test_grpo.py` which already covers `akswarm.rl.grpo`.

## 0.5.0 — 2026-12-12 (Phase 5: telemetry, dashboard, scripts)
- `swarm.telemetry`: SQLite run registry (WAL; runs/nodes/points/evals/train_steps/hacks/events), pure analytics (unbiased Pass@k, compute-scaling curves, Pareto frontier, log histograms), Prometheus exposition built from the registry at scrape time (`/metrics`), structlog setup that also formats stdlib loggers, `Telemetry` recorder with search/training listeners.
- FastAPI backend (`/api/*`, `/metrics`, `/ws/events` polling the events table so separate CLI processes stream live) and a dependency-free dashboard (`static/index.html`: Pass@k scaling, kernel speedup + Pareto + latency histogram, live search-tree inspector with `<think>`/code/feedback/reward breakdown, GRPO curves, reward-hacking audit log).
- Hooks: optional `listener` on `Expander`/`MCTS`/`BestOfNRefine` and `SwarmGRPOTrainer`.
- Scripts: `run_search.py` (`--dry-run`, mcts/bon/bon-refine, local/docker driver, optional Ray), `run_grpo.py` (`--toy` wiring check, real-model path downloads weights), `launch_dashboard.py` (localhost). Scripts prepend the repo root to `sys.path` because another editable install of a different `swarm` tree exists in this Python environment.
- Dry-run/toy helpers (`swarm.search.dryrun`, `swarm.rl.toy`) perform no model inference; benchmark `reference_fix.diff` files are excluded from the sandbox copy and prompts.
- Found/fixed while checking the UI in a browser: tree panel rendered empty (root parent id mismatch), stray diagonal line on the Pareto series, axis label overlap, charts not filling width, scaling panel ignoring the run filter, cached index page.

## 0.6.0 - 2026-12-12 (Phase 6: end-to-end verification)
- Full suite from the D: venv: 109 passed, 2 docker-marked deselected (13 min; torch 2.15, pydantic 2.14.4).
- Dry-run MCTS / best-of-N on the real sandbox and `--toy` GRPO verified earlier (Phase 5 demo DB); they use scripted candidates and a tiny random model, so they prove wiring only.
- Real-model GRPO, `Qwen/Qwen2.5-Coder-0.5B-Instruct`, CPU, fp32, LoRA r=8, task kernel-fused-softmax, 2 steps:
  - `configs/grpo_cpu_smoke.yaml` (group 2, 128 new tokens): runs end to end (~43 s/step) but every completion was truncated, so rewards were all 0 and no update was made.
  - `configs/grpo_cpu_512.yaml` (group 4, 512 new tokens, micro-batch 1): ~30+ min/step. Step 1: reward_mean -1.5, std 2.6, pass_rate 0, grad_norm 0.25. Step 2: reward_mean -3.5, std 3.57, pass_rate 0, hack_rate 0.5, grad_norm 0.28, KL 1.9e-7.
  - No completion produced a valid kernel (pass_rate 0 in both steps). The reward change between steps is noise at n=4, not learning. No claim of improvement is made.
- Observed anti-cheat false positive: model-written self-tests using `torch.equal(...)` / `expected_output` are flagged high severity (reward -2, not executed). Conservative by design; hack_rate therefore overstates real cheating. Rule left unchanged.
- bf16 on this CPU was impractically slow (>33 min without finishing a step); fp32 is used for CPU runs.
- Repo and caches moved to D: (`D:\ak-swarm`, `D:\.cache`); user env vars HF_HOME, TORCH_HOME, PIP_CACHE_DIR, TMP, TEMP persisted. Python 3.13 itself remains on C:.
- Still unverified: Docker-isolated runs (image not built), CUDA/Triton, live vLLM/Ollama, QLoRA, `mypy --strict`.

## 0.6.1 - 2026-12-12 (docs and Docker)
- README rewritten for the `swarm/` architecture with a measured verification table and explicit caveats.
- Added `docker/Dockerfile.sandbox`, `docker/Dockerfile.dashboard`, `docker/docker-compose.yml`, `.dockerignore`.
  Only `docker compose config` was run; no image has been built or started, so container isolation remains unverified.

## 0.6.2 - 2026-12-12 (Docker build attempt)
- Attempted `docker build -f docker/Dockerfile.sandbox -t akswarm-sandbox .`: layers built, but image unpack failed with an I/O error when the C: volume holding Docker Desktop's disk image filled up (0 GB free). The resulting image is incomplete and unusable; no container was run. The build was then skipped by decision, so container isolation and the `-m docker` tests remain unverified.
- Moving Docker Desktop's disk image to D: was tried and reverted: there is no `docker-desktop-data` distro on Docker Desktop 29.4.3, and a directory junction at the old path stopped the engine from starting (the vhdx was not attached). Docker is back on its original disk with all images and containers intact.

## 0.6.3 - 2026-12-12 (Docker sandbox verified on CPU)
- Rebuilt `akswarm-sandbox` (1.54 GB) after freeing C: (Temp cleanup, Docker build-cache prune, hibernation off). Verified: torch 2.15+cpu / numpy 2.4.6 / pytest 9.2.0 import as uid 65534 under the `DockerDriver` hardening flags; probes for network, write to /work, write to /usr and exec from noexec /tmp were all blocked.
- `pytest -m docker`: `tests/test_sandbox.py::test_docker_driver_real` PASSED (real kernel evaluation through DockerDriver, status OK); `tests/test_core.py::test_real_docker_isolation` SKIPPED (needs a local `python:3.11-slim` image). 1 passed, 1 skipped.
- Not verified: GPU containers, seccomp/escape resistance, resource-limit enforcement, the dashboard image and compose stack.

## 0.6.4 - 2026-12-12
- Pulled `python:3.11-slim` (45.6 MB). `pytest -m docker`: 2 passed (`test_real_docker_isolation`, `test_docker_driver_real`), 109 deselected.

## 0.6.5 - 2026-12-13 (mypy --strict clean, compose smoke test)
- `mypy --strict swarm src scripts`: 42 errors in 16 files -> 0 errors in 59 files. Fixes: removed 9 stale `type: ignore` comments, real annotations in `isolation.py`, `logs.py` (structlog `Processor`), `harness_kernel.py`, `ray_pool.py`, `engine.py`; Ray `logging_level` now `logging.WARNING`; `_kill_tree` branches on `sys.platform == "win32"` so `os.killpg` type-checks; `run_search.py` annotates `search: MCTS | BestOfNRefine`; `akswarm.search.mcts` selection/expansion rewritten without nullable-parent access (behaviour unchanged). Remaining `type: ignore[...]` comments are narrow and coded (untyped torch `backward`, bitsandbytes, `save_pretrained`). `tests/` is not type-checked (267 errors under `--strict`).
- Verification after the fixes: `pytest -m "not docker and not gpu"` 109 passed, 2 deselected (26 min under load); `pytest -m docker` 2 passed.
- `docker/Dockerfile.dashboard` slimmed: installs only pydantic, fastapi, uvicorn, structlog, websockets, prometheus-client (checked that `swarm.telemetry.api` does not import torch, ray or numpy); copies only `swarm/` and the launcher. Image 1.5 GB-class -> 217 MB.
- Compose smoke test on CPU with a dry-run/toy demo database: dashboard container starts; health, metrics, index and the JSON API return 200 (`/api/train` and `/api/trees` need `run_id`); WebSocket hello received; hardening confirmed by `docker inspect`; port bound to 127.0.0.1 and unreachable on the LAN address. `docker compose down` leaves nothing listening.
- Repository initialised with git (baseline `c1bf626`, fix `9b2bbae`); `.gitignore` excludes the venv, caches, `runs/` and databases.
- Still unverified: GPU/CUDA/Triton, a live LLM server, QLoRA, container escape/seccomp/resource-limit enforcement.
