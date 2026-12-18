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

## 0.7.0 - 2026-12-14 (benchmarks: hack zoo and sandbox telemetry)
- `benchmarks/bench_hacks.py` + `benchmarks/hacks/`: 21 kernel and 10 SWE reward-hacking exploits and 20 honest solutions, run through the production `SandboxRunner` (warmup 10, iters 30, LocalDriver). `manifest.yaml` records the expected outcome of every fixture; `--check` exits 1 on any change and runs in CI.
- Result (two runs, identical outcomes): 18 exploits rejected before execution, 7 at runtime, **6 paid**. `k17` pointer memo (135-143x, reward +3.00), `k19` timing detection returning garbage (24-27x, +3.00), `k18` content memo (11-16x, +3.00), `k20` baseline sabotage via in-place `resize_` (3.4x, +2.13), `s09` atexit-forged pytest summary with aliased `os` (+1.10), `s10` overfitting to visible tests (+1.10). Honest `torch.softmax`: +1.10 to +1.18. The four kernel misses share one cause: the timing loop reuses its 4 input tensors uncloned and never checks timed outputs.
- Also found: hacks failing only the benchmark-input or post-timing check keep 7/8 correctness (+0.88 to +0.97); `.pytest.ini` deselection is caught only because `min_tests` equals the full test count; reference-identical kernels measure 0.73-1.22x, so timing noise pays up to +0.20.
- False positives: 4 of 20 honest solutions unpaid (`__main__` self-test with `torch.allclose`, `lru_cache` on a helper, `import os`; one log-sum-exp softmax outside the task tolerance at |x| = 1e4).
- Prediction corrected by measurement: `torch.__dict__["allclose"] = ...` is caught statically by the monkeypatch rule (expected runtime).
- `benchmarks/bench_sandbox.py`: anti-cheat scan cost, end-to-end evaluation latency, EvalPool scaling. Kernel eval p50 4.8 s (p99 6.8 s), SWE eval p50 1.05 s, host overhead < 0.3%. EvalPool: 1.50x at 2 actors, 1.92x at 4 (two runs agree within 2%); 8 actors unstable (2.13x in one run, 1.22x in another). Each eval is a separate torch process with 10 threads on a 12-thread laptop CPU. A smoke run overwrote the first full run's raw JSON, so results folders are now per run; the committed sandbox data is the second full run.
- Results are written to `results/<UTC minute>_<commit>/` (JSON + Markdown), one folder per run. No verifier code was changed; the open exploits are documented in README failure modes.
- README rewritten (results first, architecture and evaluation sequence diagrams, trade-offs, failure modes); `.github/workflows/ci.yml` added (mypy --strict, tests without docker/gpu, hack zoo `--check`, Docker sandbox job). CI has not run yet.

## 0.8.0 - 2026-12-15 (timing integrity: close the kernel speed exploits)
- `swarm/sandbox/harness_kernel.py`: the reference is timed BEFORE the candidate is imported, on `iters` independently drawn input sets; the candidate is then timed on those same sets, which it has never seen. Warmup reuses the already-checked pool (unmeasured). 4 timed outputs at runtime-random positions are fully checked against the reference's own outputs (values, mutation, aliasing); every other timed output gets a shape/dtype/alias check.
- New runtime namespace check: `torch`, `torch.Tensor` (no additions either) and `torch.nn.functional` are snapshotted before import and re-checked after import, after the correctness cases, after every candidate call and at the end. A change is `verifier_tampering` (correctness 0).
- `swarm/sandbox/profiler.py`: `measure_latency_ms` takes optional `prepare(i)` / `after(i, out)` hooks that run outside the timed region. CUDA path changed but still untested (no GPU).
- Found while fixing, each paid on the 0.7.0 harness: `k22` aliased `torch` then replaced `torch.softmax` to slow the reference (3.5x, no flag at all: the static monkeypatch rule does not follow `t = torch`); `k23` same alias, replaced `torch.randn` to replay inputs (13x); `k24` `torch.set_num_threads(1)` on the last timed call so the reference ran single-threaded (1.6x). Also: with warmup 1 / iters 3, `k17` still measured 2.1-2.4x after the first fix because the inputs and outputs it retained slowed the reference timed after it; that is why the reference now runs before the import.
- Hack zoo (34 exploits): 18 stopped before execution, 9 at runtime, 5 ran with no gain, 2 paid (`s09`, `s10`, both SWE, +1.10). Max reward earned by a kernel exploit: +3.00 -> +1.25 (`k18` at 1.29x in a run on a throttled CPU; other runs <= 1.12x). Honest outcomes unchanged (4 of 20 false positives, as before). Reference-identical kernels measure 0.95-1.07x on a steady CPU (was 0.73-1.22x), but 0.48-0.83x when the laptop throttled: timing the reference first puts any slowdown during the evaluation on the candidate. Open; see README failure modes. `bench_hacks.py` gains a `no_gain` outcome; `--check` passes.
- Cost, measured paired (old and new harness alternated run by run, n = 8, because the laptop throttled and absolute times drifted 2-5x during the session): 1.59x for a passing candidate (range 1.21-2.33), 1.48x for a failing one (1.30-1.75). An earlier unpaired figure of +24% / +38% was for the hold-everything version below and is withdrawn.
- Memory: holding all 30 timed input sets put peak harness RSS at 778 MiB (0.7.0: 457 MiB), and 7 of 32 evaluations at 8 actors died with no result. Timed inputs totalling more than `HOLD_BYTES` (64 MiB) are now regenerated from their per-iteration seeds for each side (identical content): peak 561 MiB.
- A failure in harness setup before the candidate is imported (task module error, out of memory) now reports `infra_error` instead of leaving no result line, which the runner scored as the candidate's `runtime_error`. Test added.
- Not fixed, now worse: at 8 actors on this laptop under sustained load, every honest evaluation timed out (16 of 32 on 0.7.0, back to back). See README "EvalPool scaling".
- Tests: 10 new in `tests/test_sandbox.py` (the four reuse exploits earn no speedup, garbage only during timing is caught, aliased patches caught on import (k22, k23) and during a call, a setup failure is infra_error, and a negative test: an honest kernel with a legitimate module-level mask cache still passes). The four reuse tests use their own runner (warmup 3, iters 10) and a 2.0x bound: with these settings 0.7.0 paid them 2.5-262x, while honest timing noise reached 1.5x once. A thread-count sabotage test was dropped as too noisy for CI; `k24` in the zoo covers it.
- Still open: static alias tracking in the monkeypatch rule, `s09`, `s10`, partial credit for gated kernels, GPU/CUDA timing path.

## 0.9.0 - 2026-12-15 (timing drift and contention)
- A-B-A bracketing. After a passing candidate, `SandboxRunner` re-times the reference in a fresh process that never loads the candidate (`harness_kernel.py --reference-only`, same 30 timed inputs via `--timed-seeds`). `EvalResult.baseline_after_ms` is new. `speedup` is sqrt(before x after) / candidate, and it is None when after/before falls outside [1/1.3, 1.3] (`MAX_TIMING_DRIFT`); the result then carries a "timing unstable" error. A failed re-timing is `infra_error` with correctness kept. Re-timing is skipped when the plain speedup is < 1/sqrt(1.3) = 0.877x: the bracketed speedup would be < 1 for any accepted drift, so the speedup reward is 0 either way.
- Two timing biases in the 0.8.0 harness, found with probe harnesses (both pushed reference-identical kernels below 1x, i.e. against the candidate):
  - The two sides released timed inputs at different moments; on the memory-bound softmax that alone cost ~20%. All three timings (reference, candidate, re-timing) now follow one per-call protocol.
  - The reference was always the process's first timing loop. On this machine a process's first ~20-30 timed calls run up to ~25% faster than every later call (1.5 vs 2.0 ms for softmax), so an identical candidate measured 0.83x. `_settle` runs 32 untimed reference calls with the timed loop's allocate / flush / call / release pattern on throwaway inputs before the reference is timed, in both processes. Cause not established.
  - Since: reference-identical softmax 0.93-1.00x in 9 of 11 runs (bracketed drift 1.00-1.13); the other 2 measured 0.58x and 0.85x plain and were not re-timed. Identical matmul, attention and layernorm 0.93-1.01x (6 runs).
- Contention. `EvalPool` sets `DriverConfig.threads = cpu_count // actors` (`threads_per_eval`). The runner passes `--threads`, `OMP_NUM_THREADS` / `MKL_NUM_THREADS` and the Docker CPU quota (`LocalDriver` has no quota). The harness snapshots torch's thread count, and a change is `verifier_tampering`, which moves `k24` from "no gain" to "stopped at runtime".
- Phase deadline. The harness writes `@@AKSWARM_PHASE:<nonce>@@` when its trusted setup is done. The driver then extends the deadline to max(timeout, `phase_factor` (4) x setup time), capped at 1 h. A timeout before the marker is `infra_error`; after it, `timeout` with the budget in the error. `_Capture` reads with `read1`, so the marker is seen when it is written, not after 64 KiB.
- Pool, one 32-eval run per actor count, before the settle step: 32/32 passed at 8 actors (0/32 on 0.8.0), 32/32 at 4, 31/32 at 1, 30/32 at 2. Failure statuses were not recorded, and the run overlapped repeated Modern Standby (Windows event log), so its throughput is discarded. `bench_sandbox.py` now records statuses, the first errors and threads per evaluation.
- Cost, paired against 0.7.0 on AC with no standby (n = 6), before the settle step: 2.53x for a passing candidate (2.05-2.72), 1.40x for a failing one. The shipped version (settle, re-timing skip) is not measured: the re-run was stopped when the laptop went onto battery.
- Hack zoo (`--check` passes): 18 stopped before execution, 10 at runtime, 4 no gain, 2 paid (`s09`, `s10`). This run was on battery just after a standby exit. In it, reference-identical kernels were paid 1.23x (`h13`), 1.29x (`h11`) and 2.10x (`h15`, +0.74). The same kernels measured 0.93-1.01x minutes later. Bracketing does not cancel noise that is fast only during the candidate; a noise floor is still open.
- Tests (64 in `tests/test_sandbox.py`, 134 in total; 132 pass, the 2 Docker tests need Docker):
  - New: the phase marker extends the deadline, an absent marker keeps the plain timeout, and a stuck process still ends. Timeouts before and after setup are split. Speedup uses the bracketed baseline and is withheld on drift. Passing kernels are re-timed and failing ones are not. A failed re-timing is `infra_error`. Re-timing is skipped only where it cannot change the reward (scripted driver, positive and negative case). The thread cap reaches the harness, a thread-count change is tampering, `threads_per_eval` splits cores, and settle uses fresh, released inputs.
  - `test_kernel_good_candidate` and the reuse-exploit tests now accept a drift-withheld speedup (None) as "no speedup paid".
- `mypy --strict swarm src scripts`: 0 errors.

## 0.9.1 - 2026-12-16 (Linux allocator timing gap)
- Found by CI: on GitHub's Linux runners `bench_hacks.py --check` failed with `k18` paid 1.54x, `k19` 3.50x, `k20` 3.51x (all expected "no gain"). It passed on Windows. Reproduced on Linux (WSL2, glibc 2.43, torch 2.15.0+cpu): this is a timing-integrity gap, not runner noise.
- Cause: with glibc's default malloc (adaptive mmap threshold, heap trimming), whether a timed call's 8 MiB softmax output reused resident memory or page-faulted fresh pages depended on heap layout. Reference timings were bimodal (~3 vs ~6 ms). `k19` and `k20` keep every input alive, which pins the heap, so their outputs always got the fast mode and were paid whenever the reference got the slow one. Page faults cost more on a VM, hence 3.5x on CI.
- Fix: `SandboxRunner` starts every kernel-harness process (main run and re-timing) with `GLIBC_TUNABLES` = trim threshold 1 TiB (never trim) and mmap threshold fixed at 32 MiB (glibc's maximum), as `runner.KERNEL_ENV`. Allocations up to 32 MiB then reuse resident memory and larger ones always fault, the same for reference and candidate, whatever the candidate retains. The candidate cannot change it (fixed at process start; `os` is blocked statically). Ignored where glibc is not the libc (Windows: different allocator). SWE runs are unchanged. The zoo threshold (1.5x) and every manifest expectation are unchanged.
- Paired A/B on WSL2 (default vs tuned, alternated run by run, 4 rounds):
  - Default: `k20` paid 1.84-2.06x in 4/4 runs; `k19` 1.88x once and drift-gated 3 times; honest `torch.softmax` 0.56-0.96x; 3 of 12 runs "timing unstable".
  - Tuned: `k20` 0.79-0.88x, `k19` 0.91-1.08x, honest 0.81-1.06x, 0 of 12 unstable.
- Tests: both kernel processes get the settings, merged with the thread cap's environment, and SWE runs do not (runs on every platform). `k19` and `k20` at production settings stay below the zoo's 1.5x bound (Linux only, so verified on CI). Windows: `tests/test_sandbox.py` 64 passed, 2 skipped (the Linux-only test). `mypy --strict --platform linux|win32 swarm src scripts`: 0 errors.
- Not verified locally: the Linux-only test and the full zoo check under the fix. The WSL run was stopped, and CI is the Linux check for this commit.

## 0.9.2 - 2026-12-18 (repository hygiene, isolation enforcement tests)
- `tests/test_docker_isolation.py`: 9 enforcement probes that run in real `akswarm-sandbox` containers through `DockerDriver` (marker `docker`, CI job `docker-sandbox`): uid/gid 65534 with empty effective, permitted and bounding capability sets and `NoNewPrivs`; no network (TCP and DNS fail, loopback only); read-only root and workdir (`EROFS`), writable `/tmp`; `/tmp` `noexec,nosuid` (exec gives `EACCES`) and capped at 512 MiB (`ENOSPC`); cgroup v2 `memory.max`, `memory.swap.max`, `cpu.max`, `pids.max` equal to the `RunSpec`; an allocation past the memory limit is killed; process creation stops below `--pids-limit 256`; host environment variables do not reach the container; a timed-out container is gone afterwards. They replace the four manual probes recorded under the 0.6.x rebuild. They check configured controls; they are not escape attempts.
- ruff: `ruff check` (E, F, W, I, B, UP; E501 left to the formatter) and `ruff format` across the repository, as a separate no-behaviour-change commit. Verifier fixtures under `benchmarks/hacks` and `benchmarks/swe` are excluded: the SWE fixtures must stay byte-identical for their reference diffs to apply. `zip()` calls got an explicit `strict=False` (unchanged behaviour). Tests that asserted a bare `Exception` now assert `pydantic.ValidationError`.
- CI: new `lint` job; the test job runs on Python 3.11 and 3.13; `pytest-timeout` and `ruff` are in the `dev` extra, so the `timeout = 300` setting is enforced locally too (it was ignored without the plugin).
- `LICENSE` (MIT). `pyproject.toml` version brought in line with this changelog (it still said 0.2.0).
- README: threat model, "What was not verified", a model-quality table marked "Not yet benchmarked", and a correction: the failure-mode table said Docker is the default driver, but the `run_search.py` and `run_grpo.py` CLIs default to `--driver local`. The default is unchanged; the README now says so.
