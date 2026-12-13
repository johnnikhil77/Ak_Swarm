# AK-SWARM

A distributed, self-improving engine for fixing software bugs (SWE) and optimising GPU kernels, built on
test-time search (MCTS with PUCT, Best-of-N) and verifiable-reward RL (GRPO). Python 3.11+, Pydantic v2,
Ray, Docker, PyTorch.

Architectural invariants are in [CLAUDE.md](CLAUDE.md); the engineering log is in [CHANGELOG.md](CHANGELOG.md).

> **Status: working on CPU, mostly unverified at scale.** Every subsystem is implemented and tested on a
> Windows 11 CPU machine (109 tests pass). No claim is made about model quality: the only real-model run
> was a 2-step GRPO smoke test in which no completion passed. See [Verification status](#verification-status).

## Architecture

| Package | Role |
|---|---|
| `swarm/core` | Pydantic v2 schemas (`Task`, `EvalResult`, `RewardBreakdown`, `Node`, ...), task discovery, hardware detection, reward function |
| `swarm/sandbox` | `IsolationDriver` (`LocalDriver` dev-only, `DockerDriver`), kernel harness, profiler, anti-cheat, unified-diff applier, `SandboxRunner`, Ray `EvalPool` |
| `swarm/search` | Async LLM clients (vLLM/OpenAI-compatible, Ollama), PUCT MCTS, Best-of-N with refinement, prompts, diagnostics parsing |
| `swarm/rl` | Reward engine, curriculum buffer, LoRA helpers, rollout worker, `SwarmGRPOTrainer` (reuses `akswarm.rl.grpo` and `akswarm.rl.hf_policy`) |
| `swarm/telemetry` | SQLite run registry, Pass@k / scaling analytics, Prometheus `/metrics`, FastAPI backend with a WebSocket event stream, single-file dashboard |
| `benchmarks/` | 4 kernel tasks (fused softmax, layernorm, mini flash-attention, matmul) and 2 SWE fixtures |
| `src/akswarm` | v0 components (generic MCTS/Best-of-N, GRPO math, `HFPolicy`, Docker runner), kept and tested |

Key properties:

- **Untrusted code never runs in the orchestrator.** Candidate kernels and model diffs run only through an
  `IsolationDriver`. `LocalDriver` is **not** a security boundary.
- **Anti-reward-hacking, twice.** An AST/diff scan runs before execution (high severity means the candidate is
  never executed); the harness then re-checks at runtime (pristine torch primitives, runtime-random inputs,
  reference computed before the candidate is imported, input-mutation and alias checks, rotating bench inputs,
  nonce-tagged result line). Flags feed `RewardBreakdown.hack_penalty`.
- **Speedup only counts when `correctness == 1.0`.**
- **Reward:** `format + correctness + speedup - hack_penalty`, with speedup = `clip(log(base/candidate), 0, R_max)`.
- **GRPO:** group-normalised advantages, clipped surrogate, k3 KL to the reference policy (the adapter-disabled
  base model under LoRA), exact micro-batch gradient accumulation, zero advantage for zero-variance groups.

## Install

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install setuptools wheel
.\.venv\Scripts\python.exe -m pip install -e ".[dev,search,rl,telemetry]" --no-build-isolation
.\.venv\Scripts\python.exe -m pytest -q -m "not docker"
```

Extras: `search`, `rl`, `telemetry`, `gpu`, `dev`. The full suite took 13 minutes on a 12-core CPU machine with
about 16 GB RAM (Ray actors and one torch import per sandbox evaluation dominate).

## Usage

Dry run (no model inference: a scripted client replays a wrong kernel, then the starter, or the reference
fix for SWE tasks). It exercises the real sandbox and telemetry, so its numbers say nothing about model quality:

```powershell
python scripts/run_search.py --config configs/search_mcts.yaml --db runs/telemetry.db `
    --tasks kernel-fused-softmax --algorithm mcts --dry-run
```

Real search against an OpenAI-compatible server (vLLM) or Ollama: set `llm` in the config, drop `--dry-run`.
Add `--driver docker --image akswarm-sandbox` to isolate evaluations, `--ray-actors N` to parallelise.
The LLM clients are tested only against `httpx.MockTransport`, never a live server.

GRPO:

```powershell
python scripts/run_grpo.py --toy --steps 2 --db runs/telemetry.db            # wiring check, tiny random model
python scripts/run_grpo.py --config configs/grpo_cpu_512.yaml --steps 2 `    # real model (downloads weights)
    --db runs/telemetry.db --out-dir runs/grpo --tasks kernel-fused-softmax
```

Dashboard (binds `127.0.0.1`; it shows model reasoning and code and has **no authentication**):

```powershell
python scripts/launch_dashboard.py --db runs/telemetry.db --port 8080
```

Panels: Pass@k vs compute, kernel speedup with Pareto frontier and latency histogram, live search tree with a
node inspector, GRPO curves, reward-hacking audit log. Prometheus metrics are at `/metrics`.

## Docker

```powershell
docker build -f docker/Dockerfile.sandbox -t akswarm-sandbox .           # sandbox image for DockerDriver
docker compose -f docker/docker-compose.yml up dashboard                  # dashboard on 127.0.0.1:8080
```

- `docker/Dockerfile.sandbox`: Python, CPU PyTorch, numpy and pytest only. `DockerDriver` adds `--network none`,
  `--read-only`, `--cap-drop ALL`, `no-new-privileges`, user 65534, memory/cpu/pids limits, a read-only `/work`
  mount and a `noexec` tmpfs (exec is allowed only for GPU runs, which need JIT compilation).
- `docker/Dockerfile.dashboard` and `docker/docker-compose.yml`: the dashboard, loopback-only, read-only root
  filesystem, non-root user, all capabilities dropped. The image (217 MB) installs only the telemetry runtime
  dependencies because `swarm.telemetry` does not import torch or ray; if that ever changes the container
  fails at start-up with an `ImportError`. The `sandbox` compose service is build-only; compose never runs
  untrusted code. Mount a directory containing `telemetry.db` at `./runs` (compose maps it to `/data`).
- **Compose smoke test (dashboard, CPU, demo data): passed.** `docker compose up -d dashboard` starts, `/healthz`,
  `/metrics`, `/`, `/api/runs`, `/api/passk`, `/api/scaling`, `/api/kernels`, `/api/failures`, `/api/hacks` return
  200, `/api/train` and `/api/trees` return 200 with a `run_id` (422 without one, by design), and `/ws/events`
  sends its hello message. `docker inspect` confirms user `akswarm`, read-only root, `cap_drop ALL`,
  `no-new-privileges`, and a `127.0.0.1`-only port binding; the port was not reachable on the machine's LAN
  address. The data was a dry-run/toy demo database, so this checks serving, not result quality. Not tested:
  restart behaviour, concurrent clients, a database written live by another container, browser rendering
  from inside the container (the UI was checked in a browser outside Docker earlier).
- **`akswarm-sandbox` is built and verified on CPU.** The sandbox image (1.54 GB)
  builds, imports torch/numpy/pytest as uid 65534, and `tests/test_sandbox.py::test_docker_driver_real` passes:
  a real kernel evaluation through `DockerDriver` returns `OK`. With the `DockerDriver` flags, four probes inside
  a container were blocked: outbound network, writing to the `/work` mount, writing to `/usr`, and executing
  from the `noexec` `/tmp`. This is a smoke check, not a security audit: kernel/runtime escapes, resource-exhaustion
  limits and seccomp behaviour were not tested.
  The v0 test `tests/test_core.py::test_real_docker_isolation` also passes (it needs a local
  `python:3.11-slim` image). Building needs roughly 6 GB free on the drive holding Docker's disk image; a first
  attempt failed with an I/O error when that drive filled up. Firecracker isolation is
  deliberately not implemented: it needs KVM and a guest agent that cannot be verified here.

## Verification status

Measured on Windows 11, Python 3.13, torch 2.15 **CPU** build, Ray 2.61, Docker 29 (daemon available, no image built).

| Area | Verified | Not verified |
|---|---|---|
| Sandbox, anti-cheat, diff applier | 40 tests: hack cases, timeouts, env scrubbing, stdout spoofing, stale-cache catch, SWE good/bad diffs, all four starter kernels on CPU; one real-Docker kernel evaluation (CPU) and four isolation probes | Docker seccomp/escape testing, GPU containers, Firecracker (not built) |
| Ray eval pool | Ordering and isolation with 2 actors | Multi-node clusters |
| Search | MCTS/Best-of-N end to end on the real sandbox with scripted completions; PUCT, budgets, caching | Any live LLM server, real model quality |
| GRPO | Gradient-checked math; a toy loop that learns (reward about 0.27 to 1.06 over 30 steps on a tiny random GPT-2) | Learning on real code generation |
| Real-model GRPO | `Qwen2.5-Coder-0.5B-Instruct`, CPU, fp32, LoRA, 2 steps x group 4, 512 tokens (30+ min/step): pipeline runs end to end, **pass rate 0 in both steps, no learning shown** | Anything beyond a smoke test |
| Telemetry / dashboard | 9 tests plus manual browser check against dry-run and toy data | Load, auth (none exists), automated UI tests |
| Typing | `mypy --strict swarm src scripts`: 0 errors in 59 files (mypy 2.4.1, pydantic plugin); a few narrow, coded `type: ignore` comments remain for untyped torch and bitsandbytes calls | `mypy --strict tests` reports 267 errors; the tests are not part of the typing target |
| Hardware | CPU | **CUDA event timing, Triton starter, `--gpus`, QLoRA: untested (no GPU here)** |

Known caveats:

- The anti-cheat flags any `.equal`/`.allclose` access and `expected_output` references as high severity. In the
  real-model run this fired on model-written self-tests, so `hack_rate` overstates actual cheating.
- Residual cheating risk, documented: pointer- or content-keyed memoisation, and the candidate shares the
  harness process.
- bf16 on this CPU was impractically slow; CPU runs use fp32.
- Pass@k assumes independent samples: exact for Best-of-N and RL rollouts, approximate for tree search.
- Dry-run speedups (for example softmax 0.62x) come from scripted naive starters and mean nothing.
- Windows: Docker needs Linux containers; Ray on Windows is upstream-experimental. Another editable install of a
  different `swarm` tree on the same Python can shadow this repo when the working directory is elsewhere; the
  scripts prepend the repo root to `sys.path`, and a dedicated venv avoids the problem.

## v0 components (`akswarm`)

Generic `akswarm.search.best_of_n` / `mcts`, `akswarm.sandbox.docker`, `akswarm.distributed.ray_runtime`,
`akswarm.rl.grpo`, and `akswarm.rl.hf_policy.HFPolicy` (left-padding-aware forward, KV-cached sampling). Verified
on a tiny random GPT-2 only: padding invariance, KV-cache logits equal full-forward logits, EOS masking.
The Qwen 0.5B smoke run above loaded a real pretrained model through `swarm.rl`, but only for 2 steps. Without LoRA
the reference model is a full deep copy (2x weight memory); `swarm.rl` uses the adapter-disabled base model instead.
No autocast, multi-GPU or sharding.
