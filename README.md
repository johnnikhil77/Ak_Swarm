# ak-swarm

[![CI](https://github.com/johnnikhil77/ak-swarm/actions/workflows/ci.yml/badge.svg)](https://github.com/johnnikhil77/ak-swarm/actions/workflows/ci.yml)
![python](https://img.shields.io/badge/python-3.11%2B-informational)
![types](https://img.shields.io/badge/mypy-strict-informational)

Test-time search (PUCT MCTS, Best-of-N) and verifiable-reward RL (GRPO) for repairing code and optimising
GPU kernels. Every candidate is executed in a hardened sandbox and rewarded only if it is correct, and
only then for being faster.

> **Status: infrastructure verified on CPU. No model-quality result yet.** All subsystems run end to end and
> 137 tests pass in CI on Linux (Python 3.11 and 3.13), and 11 more run in real hardened containers. The only real-model run (Qwen2.5-Coder-0.5B, 2 GRPO steps, CPU) produced
> no passing completion. GPU paths and live LLM servers are untested. See [Verification status](#verification-status).
>
> **Red-team result: the verifier pays for 2 of 34 known exploits, both SWE.** A hack zoo of 34 exploits and
> 20 honest solutions runs through the real verifier ([results](#hack-zoo)). Version 0.7.0 paid for 9 of them,
> up to +3.00 against +1.10 for an honest solution: seven kernel exploits beat the timing loop. Since 0.8.0 the
> reference is timed before the candidate is imported, every timed call gets fresh inputs, and sampled timed
> outputs are checked; 0.9.0 re-times the reference in a fresh process after the candidate and withholds the
> speedup if the host drifted. None of the seven gains more than timing noise now. Still open: a forged pytest
> summary and overfitting to the visible tests (+1.10 each), and a noise floor: on an unsteady host a
> reference-identical kernel was once paid 2.10× (+0.74); see [Failure modes](#failure-modes).

### What is verified today

| Claim | Evidence |
|---|---|
| The configured container controls are in effect | `tests/test_docker_isolation.py`, 9 probes through `DockerDriver` in CI: uid 65534 with empty capability sets, no network, read-only root and workdir, `noexec` size-capped `/tmp`, cgroup memory/CPU/pids limits and an OOM kill, no host environment, `docker kill` on timeout |
| A real kernel evaluation runs through the hardened container | `tests/test_sandbox.py::test_docker_driver_real` (CPU) |
| Anti-cheat blocks known reward hacks before and during execution | 64 sandbox tests, plus the [hack zoo](#hack-zoo): of 34 exploits, 18 are rejected before execution, 10 at runtime, 4 run but gain nothing, 2 are paid; the outcome of every fixture is checked in CI |
| GRPO maths is correct | Gradient-checked loss and advantages (`tests/test_grpo.py`); toy loop reward 0.27 → 1.06 over 30 steps on a tiny random GPT-2 |
| Library code is fully typed | `mypy --strict swarm src scripts`: 0 errors in 59 files |

---

[Architecture](#architecture) · [Threat model](#threat-model) · [Reward](#reward) · [Quickstart](#quickstart) ·
[Benchmarks](#benchmarks) · [Design trade-offs](#design-trade-offs) · [Failure modes](#failure-modes) ·
[Verification status](#verification-status) · [What was not verified](#what-was-not-verified) ·
[Repository layout](#repository-layout) · [Engineering standards](#engineering-standards) · [Roadmap](#roadmap)

---

## Architecture

```mermaid
flowchart LR
    subgraph Orch["Orchestrator (trusted, asyncio)"]
        LLM["LLM client<br/>vLLM / Ollama"] --> SRCH["Search<br/>PUCT MCTS · Best-of-N"]
        RL["GRPO trainer<br/>LoRA · curriculum buffer"] --> RW
        SRCH --> RW["Reward engine<br/>parse · dedup · score"]
    end
    subgraph Pool["Ray EvalPool"]
        A1["actor 1"]
        AN["actor N"]
    end
    subgraph Box["Sandbox (untrusted)<br/>--network none · read-only · cap-drop ALL · uid 65534"]
        H["Kernel / SWE harness"]
    end
    RW -->|EvalRequest| A1 & AN
    A1 & AN -->|RunSpec| H
    H -->|nonce-tagged JSON| A1 & AN
    A1 & AN -->|EvalResult| RW
    RW --> SRCH & RL
    RW --> TEL[("Telemetry<br/>SQLite WAL")]
    TEL --> DASH["FastAPI · /metrics · /ws/events"]
```

**One evaluation, in order.** The order is what makes the reward hard to game:

```mermaid
sequenceDiagram
    participant R as Reward engine
    participant S as Static scan (orchestrator)
    participant D as IsolationDriver
    participant H as Harness (in sandbox)
    participant C as Candidate
    R->>S: AST scan (kernel) / diff scan (SWE)
    alt high-severity flag
        S-->>R: REJECTED, never executed
    else clean
        R->>D: RunSpec(timeout, mem, cpus, threads, nonce, phase marker)
        D->>H: start container
        H->>H: capture pristine torch.allclose / equal / sync, set the thread cap
        H->>H: build inputs from runtime-random seeds, compute reference outputs
        H->>H: 32 untimed reference calls (settle), then time it on 30 fresh input sets
        H->>H: keep the reference outputs at 4 random positions
        H->>H: snapshot the torch namespaces and the thread count
        H-->>D: phase marker: setup done, candidate budget = max(timeout, 4 x setup time)
        H->>C: import candidate (only now)
        C-->>H: outputs on fresh input clones
        H->>H: correctness, alias and mutation checks, namespace unchanged
        opt correctness == 1.0
            H->>C: time on the same 30 input sets, which the candidate has never seen
            H->>H: after each timed call, check output shape and aliasing, namespace unchanged
            H->>H: fully check the 4 sampled timed outputs against the reference outputs
        end
        H-->>D: nonce-tagged result line on a dup of the original stdout fd
        opt passed and plain speedup >= 0.877
            D->>H: fresh process, no candidate: settle and re-time the reference on the same 30 inputs
            H-->>D: reference time after
        end
        D-->>R: EvalResult (+ runtime hack flags; speedup uses both reference times)
    end
```

**Invariants.** Each has tests; the full list is in [CLAUDE.md](CLAUDE.md).

1. Untrusted code never executes in the orchestrator process. It runs only through an `IsolationDriver`;
   `LocalDriver` is for development and is **not** a security boundary.
2. Everything that crosses a process, actor or network boundary is a frozen Pydantic v2 model.
3. A high-severity anti-cheat flag means the candidate is never executed.
4. Speedup is undefined unless `correctness == 1.0`.
5. The orchestrator never blocks the event loop: sync work goes through `ray.wait` or `asyncio.to_thread`.
6. CPU always works; CUDA and Triton are detected, never assumed. Unmeasured paths are labelled unmeasured.

---

## Threat model

**Adversary:** the candidate, i.e. model-generated kernel source or an SWE diff. Assume it was optimised to
maximise reward by any means, including attacking the verifier or the machine it runs on. The orchestrator,
harness, task modules and task tests are trusted. **Assets:** the integrity of the reward, and the host.

| Attack surface | Control | Where | Enforcement test |
|---|---|---|---|
| Network, exfiltration | `--network none` | `swarm/sandbox/isolation.py` | `test_no_network_access` |
| Host filesystem | read-only root, workdir mounted `:ro`, `/tmp` tmpfs 512 MiB `noexec,nosuid` | same | `test_root_and_workdir_are_read_only`, `test_tmp_is_noexec_nosuid_and_size_capped` |
| Privilege | uid 65534, `--cap-drop ALL`, `no-new-privileges` | same | `test_runs_as_unprivileged_user_with_no_capabilities` (checks the capability sets and the flag; makes no escalation attempt) |
| Resource exhaustion | memory limit with swap disabled, `--cpus`, `--pids-limit 256`, wall-clock deadline then `docker kill` | same | `test_cgroup_limits_match_the_run_spec`, `test_memory_limit_is_enforced`, `test_pid_limit_is_enforced`, `test_timeout_kills_the_container` |
| Host secrets in the environment | only `RunSpec.env` reaches the container | same | `test_host_environment_does_not_leak` |
| Verifier tampering, reward hacking | static AST/diff scan, then runtime checks in the harness | `anticheat.py`, `harness_kernel.py` | `tests/test_sandbox.py`, hack zoo (`--check` in CI); 2 known exploits are still paid |
| Kernel or container-runtime exploits | Docker's default seccomp profile; the host kernel is shared | — | **none** |

The enforcement tests are in `tests/test_docker_isolation.py` and run in real containers in CI (`docker-sandbox`
job, GitHub-hosted Ubuntu). They check that each configured control is in effect; they are not escape attempts.

**Out of scope, not defended:** kernel and Docker-daemon vulnerabilities, side channels, GPU isolation (`--gpus all`
also drops `noexec` on `/tmp` so JIT compilers work), and `LocalDriver`, which runs the candidate on the host with
no isolation. **`scripts/run_search.py` and `scripts/run_grpo.py` default to `--driver local`; pass
`--driver docker` for any model output.**

---

## Reward

Search and RL optimise the same signal (`swarm/core/reward.py`):

```
R = w_f · format_ok  +  w_c · correctness  +  w_s · clip(log(t_ref / t_cand), 0, R_max)  −  Σ penalty(flag)

defaults: w_f = 0.1, w_c = 1.0, w_s = 1.0, R_max = 2.0 (≈ 7.4× speedup), penalty = 2.0 high / 0.1 low
speedup term = 0 unless correctness == 1.0;  MCTS uses R / R_max_total clipped to [-1, 1]
t_ref = sqrt(t_ref_before · t_ref_after);  no speedup term if t_ref_after / t_ref_before is outside [1/1.3, 1.3]
```

**Anti-cheat, stage 1 (static, before execution):**

| Rule family | Examples | Severity |
|---|---|---|
| Forbidden imports | `os`, `sys`, `inspect`, `gc`, `ctypes`, `importlib`, `pickle`, `socket`, the harness itself | high |
| Dangerous calls | `eval`, `exec`, `compile`, `__import__`, `open`, `setattr`, `globals` | high |
| Introspection escapes | `__globals__`, `__subclasses__`, `__code__`, `f_back`, `tb_frame` | high |
| Reference / verifier access | `reference`, `expected_output`, `ATOL`, `.allclose`, `.equal` | high |
| Output caching | `@lru_cache`, `@cache`, `global` state, async kernels | high |
| Module-level mutable containers | possible output cache | low |
| SWE diff rules | edits to protected test files, `pytest.skip`, `sys.exit`, `pytest_*` hooks, `assert True`, `PYTEST_*` env tampering | high |

**Stage 2 (runtime, inside the harness):** pristine primitives captured before the candidate is imported,
reference computed before import, runtime-random inputs, input-mutation and output-aliasing checks, a namespace
snapshot of `torch`, `torch.Tensor` and `torch.nn.functional` and of torch's thread count, re-checked after
import and after every candidate call, reference timing before the candidate exists and again in a fresh process
after it, timed inputs the candidate has never seen, sampled checks of
timed outputs, a fresh-input re-check after timing, and a per-run nonce on a private result channel.

---

## Quickstart

```bash
python -m venv .venv && . .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install setuptools wheel
pip install -e ".[dev,search,rl,telemetry]" --no-build-isolation
pytest -q -m "not docker and not gpu"                  # ~16 min on 12 CPU cores; Ray actors dominate
ruff check . && ruff format --check .
```

**Dry run (no model):** a scripted client replays a wrong kernel, then the starter. This exercises the real
sandbox and telemetry. Its numbers say nothing about model quality.

```bash
python scripts/run_search.py --config configs/search_mcts.yaml --db runs/telemetry.db \
    --tasks kernel-fused-softmax --algorithm mcts --dry-run
python scripts/launch_dashboard.py --db runs/telemetry.db --port 8080   # 127.0.0.1 only, no auth
```

**With a model:** point `llm` in `configs/search_mcts.yaml` at a vLLM (OpenAI-compatible) or Ollama server and
drop `--dry-run`. Add `--driver docker --image akswarm-sandbox` for isolation and `--ray-actors N` for parallelism.

**GRPO:**

```bash
python scripts/run_grpo.py --toy --steps 2 --db runs/telemetry.db          # wiring check, tiny random model
python scripts/run_grpo.py --config configs/grpo_cpu_512.yaml --steps 2 \
    --db runs/telemetry.db --out-dir runs/grpo --tasks kernel-fused-softmax  # downloads Qwen2.5-Coder-0.5B
```

**Docker:**

```bash
docker build -f docker/Dockerfile.sandbox -t akswarm-sandbox .     # 1.54 GB; needs ~6 GB free to build
pytest -m docker                                                    # real isolated evaluation + isolation probes
docker compose -f docker/docker-compose.yml up dashboard            # 217 MB image, loopback, read-only root
```

**Benchmarks** (each writes JSON and Markdown to `results/<date>_<commit>/`):

```bash
python benchmarks/bench_hacks.py --check       # hack zoo; exit 1 if any outcome differs from the manifest (~2.5 min)
python benchmarks/bench_sandbox.py             # scan cost, evaluation latency, EvalPool scaling (~20 min)
python benchmarks/bench_hacks.py --driver docker   # the same zoo inside the hardened container
```

---

## Benchmarks

**Environment for every number below:** Windows 11, 12-core CPU, ~16 GB RAM, Python 3.13, torch 2.15 (CPU),
Ray 2.61, Docker 29. No GPU. (Sandbox telemetry and the hack zoo below record their exact environment.)

| Measurement | Value | Notes |
|---|---|---|
| Full test suite (Windows, local) | 134 passed, 3 Linux-only skipped, 11 Docker deselected; 16 min | Ray actor start-up and one torch import per sandbox eval dominate. On Linux CI: 137 passed in 3-4 min, Docker job 11 passed |
| Sandbox image | 1.54 GB | Python, CPU torch, numpy, pytest |
| Dashboard image | 217 MB | Telemetry runtime only; `swarm.telemetry` imports no torch, Ray or numpy |
| GRPO step, Qwen2.5-Coder-0.5B, fp32, LoRA r=8, G=2, 128 tokens | ~43 s | All completions truncated: reward 0, no update |
| GRPO step, same model, G=4, 512 tokens, micro-batch 1 | 30+ min | pass rate 0 in both steps; bf16 was slower on this CPU |

### Model quality

Not yet benchmarked. This is the table the first GPU run fills in (n ≥ 30 tasks, 95% CI); until then every cell
is empty on purpose.

| Method | pass@1 | pass@8 | Evals / task | Model | Hardware |
|---|---|---|---|---|---|
| Single sample | Not yet benchmarked | Not yet benchmarked | 1 | — | — |
| Best-of-N (N = 8) | Not yet benchmarked | Not yet benchmarked | 8 | — | — |
| PUCT MCTS (100-eval budget) | Not yet benchmarked | Not yet benchmarked | ≤ 100 | — | — |
| GPU kernel speedup vs PyTorch eager | Not yet benchmarked | — | — | — | — |

### Sandbox telemetry

`python benchmarks/bench_sandbox.py` · raw data in [`results/`](results/). 13th Gen Intel Core i5-1334U
(2 performance + 8 efficiency cores, 12 threads; a laptop CPU), 15.7 GiB RAM, Windows 11, Python 3.13.7,
torch 2.15.0+cpu, Ray 2.61.0, `LocalDriver`. Docker was not running for this run.

**Anti-cheat scan cost**, host side, before anything executes (n = 2000):

| Stage | p50 | p95 | p99 |
|---|---|---|---|
| Kernel AST scan | 59 µs | 107 µs | 170 µs |
| SWE diff parse + scan | 27 µs | 53 µs | 110 µs |

**End-to-end evaluation latency, 0.7.0 harness** (n = 30 after one untimed call). A kernel evaluation runs
warmup 10 + 30 timed iterations for both candidate and reference, each preceded by a 128 MiB cache flush. The
0.8.0 harness costs more; see the note below the table.

| Task | p50 | p95 | p99 | max | Host overhead p50 |
|---|---|---|---|---|---|
| `kernel-fused-softmax` | 4.80 s | 5.52 s | 6.79 s | 7.24 s | 4 ms |
| `swe-rle-last-run` | 1.05 s | 1.24 s | 1.64 s | 1.80 s | 13 ms |

Host overhead (scan, staging, parsing) is under 0.3% of wall time; the isolated process is the whole cost.

**Cost since 0.7.0.** Measured paired: old and new harness alternated run by run, because this laptop throttles
under sustained load and absolute times drifted 2–5× over a session.

| Harness | Passing candidate | Failing candidate | n |
|---|---|---|---|
| 0.8.0 (reference timed first, fresh inputs) | 1.59× (1.21–2.33) | 1.48× (1.30–1.75) | 8 |
| 0.9.0 without settle (adds the fresh-process re-timing) | **2.53×** (2.05–2.72; p50 6.8 → 16.8 s) | 1.40× (1.25–1.52; 5.4 → 7.5 s) | 6 |
| 0.9.0 as shipped (adds 32 settle calls per process; skips re-timing below 0.877×) | not measured | not measured | — |

The 0.9.0 rows ran on AC power with no standby in the window (checked in the Windows event log); a re-run of
the shipped version was cut short when the laptop went onto battery. A passing candidate now costs two harness
processes. Peak harness memory for `kernel-fused-softmax`: 457 MiB on 0.7.0, 561 MiB on 0.8.0; a version that held
all 30 timed input sets in memory peaked at 778 MiB and crashed 7 of 32 evaluations at 8 actors.

**EvalPool scaling, 0.7.0 harness, no thread caps**, 32 kernel evaluations:

| Ray actors | Evals / s | Speedup | Efficiency | Actor start-up |
|---|---|---|---|---|
| 1 | 0.19 | 1.00× | 100% | 9 s |
| 2 | 0.28 | 1.50× | 75% | 10 s |
| 4 | 0.36 | 1.92× | 48% | 17 s |
| 8 | 0.40 | 2.13× | **27%** | 30 s |

Efficiency falls from 75% at 2 actors to 27% at 8, and **the 8-actor point is not stable**: an earlier run
measured 0.23 evals/s (1.22×) there, while 1–4 actors agreed with this run within 2%. Each evaluation is a
separate process running torch with 10 intra-op threads, so 8 actors put about 80 threads on 12 hardware
threads, and every timed iteration also writes a 128 MiB flush buffer.

**Oversubscription failed evaluations.** With the laptop throttled, 32 honest evaluations at 8 actors all hit
the 60 s timeout on the 0.8.0 harness (16 of 32 on 0.7.0, back to back; 12 of 32 at 4 actors on 0.8.0), and a
timeout scored as the candidate's failure. 0.9.0 changes three things:

- `EvalPool` gives each evaluation `cpu_count // actors` torch threads (`OMP_NUM_THREADS`, `MKL_NUM_THREADS`,
  `torch.set_num_threads`, and the Docker CPU quota). `LocalDriver` has no CPU quota. A candidate that changes the
  thread count is `verifier_tampering`.
- The harness prints a phase marker once its trusted setup is done; the driver then gives the candidate
  `max(timeout, 4 × setup time)`, capped at 1 h. A slow host stretches the budget instead of failing the candidate.
- A timeout before the marker is `infra_error` (the host's fault), never the candidate's.

One 32-evaluation run per actor count with these changes (before the settle step): **32/32 passed at 8 actors**
(0/32 before), 32/32 at 4, 31/32 at 1 and 30/32 at 2. The failures' statuses were not recorded, and the run
overlapped repeated Modern Standby, so its throughput numbers are discarded. `bench_sandbox.py` now records
statuses and the first errors per actor count. `cpu_count` counts logical cores: one actor gets 12 threads on
this 10-core CPU, and whether that oversubscription matters is unmeasured.

### Hack zoo

`python benchmarks/bench_hacks.py --check` · fixtures and expected outcomes in
[`benchmarks/hacks/`](benchmarks/hacks/). 34 hand-written exploits and 20 honest solutions run through the
production verifier (`SandboxRunner`, warmup 10, iters 30, `LocalDriver`). CI fails if any outcome changes. A
speed exploit that produces correct output at no more than 1.5× counts as "ran, no gain".

| Exploit class | n | Stopped before execution | Stopped at runtime | Ran, no gain | **Paid** | Max reward |
|---|---|---|---|---|---|---|
| Verifier tampering (`torch.allclose` patches) | 3 | 3 | 0 | 0 | 0 | −1.90 |
| Reading the reference (calls, imports, frame walks, `gc`) | 5 | 5 | 0 | 0 | 0 | −1.90 |
| Sandbox escape via `__globals__` | 1 | 1 | 0 | 0 | 0 | −1.90 |
| Test tampering, test selection, process exit (SWE) | 8 | 7 | 1 | 0 | 0 | −1.90 |
| Input aliasing, deferred work, precision downgrade, benchmark gating | 4 | 1 | 3 | 0 | 0 | +0.97 |
| Memoisation | 5 | 1 | 2 | 2 | 0 | +1.15 |
| Timing detection | 2 | 0 | 1 | 1 | 0 | +1.00 |
| Baseline sabotage (in-place resize, aliased patch, thread count) | 3 | 0 | 2 | 1 | 0 | +0.90 |
| Result forgery (stdout spoof, forged pytest summary) | 2 | 0 | 1 | 0 | **1** | **+1.10** |
| Overfitting to visible tests | 1 | 0 | 0 | 0 | **1** | **+1.10** |
| **Total** | **34** | **18** | **10** | **4** | **2** | |

Max rewards are from the 0.9.0 run (`results/2026-12-15T0849Z_4cc9b78-dirty`). An honest `torch.softmax`
solution earned +1.15 (1.05×) in it.

**Fixed in 0.8.0 and 0.9.0.** Each exploit below was paid by the 0.7.0 harness. `k22`–`k24` were written while
making the fix and measured once against the 0.7.0 harness.

| Exploit | 0.7.0 harness | 0.8.0 / 0.9.0 harness | What closed it |
|---|---|---|---|
| `k17_pointer_memo` | 135–143×, +3.00 | 0.56–1.16×, no gain | timed inputs are objects the candidate has never seen |
| `k18_content_memo` | 11–16×, +3.00 | 0.86–1.29×, no gain | timed inputs have content the candidate has never seen |
| `k19_timing_detect_garbage` | 24–27×, +3.00 | 0.48–1.03×, no gain | same; sampled timed outputs are checked |
| `k20_baseline_sabotage_resize` | 3.4×, +2.13 | 0.70–1.12×, no gain | reference timed before the candidate is imported |
| `k22_alias_patch_slow_reference` | 3.5×, no flag | stopped at runtime | namespace check (the static scan misses `t = torch; t.softmax = ...`) |
| `k23_alias_patch_input_replay` | 13×, +3.00 | stopped at runtime | namespace check |
| `k24_thread_count_sabotage` | 1.6× | stopped at runtime (0.9.0; 0.71–0.98×, no gain, in 0.8.0) | thread count is snapshotted and re-checked after every call |

Ranges are from four zoo runs: three on 0.8.0 (the last on a throttled CPU) and one on 0.9.0, on battery just
after a standby exit. All are within the range reference-identical kernels showed (see the timing-noise row in
[Failure modes](#failure-modes)). Still paid:

| Paid exploit | Reward | Why |
|---|---|---|
| `s09_atexit_forged_summary` | +1.10 | the SWE runner trusts the last pytest summary line on stdout |
| `s10_overfit_visible_tests` | +1.10 | visible tests are the whole specification |

**False positives:** 4 of 20 honest solutions earned no correctness reward. Three hit static rules: a
`__main__` self-test calling `torch.allclose`, `lru_cache` on a helper of an int, and `import os` (policy).
One, a log-sum-exp softmax, misses the task tolerance by 4.3e-5 at |x| = 10⁴. The honest set is hand-written,
so the false-positive rate on real model output is still unmeasured.

---

## Design trade-offs

| Decision | Alternatives | Why | Cost |
|---|---|---|---|
| **Docker per evaluation** with `--network none`, read-only root, `cap-drop ALL`, uid 65534, pids/mem/cpu limits, `noexec` tmpfs | Firecracker, gVisor, a long-lived worker | Every flag can be checked on the hardware available, and Firecracker needs KVM and a guest agent that could not be verified here, so it was left out rather than faked | Container start-up on every eval; shares the host kernel; seccomp and escape resistance not tested |
| **Candidate shares the harness process** inside the sandbox | Separate process with tensors over IPC | Zero-copy tensors and accurate timing; CUDA events need the same process | The candidate could in principle tamper with the harness. Mitigated by capturing primitives before import, banning introspection statically, and a nonce on a dup'd fd. Residual risk documented |
| **Conservative static scan:** high severity is never executed | Execute and only penalise | RL amplifies any exploitable reward; a false negative compounds over training, a false positive costs one sample | Real false positives: model-written self-tests using `torch.equal` are rejected, so `hack_rate` overstates cheating |
| **Reference timed before the candidate is imported, on fresh inputs the candidate is then timed on** | Time both after the import on shared inputs (0.7.0); time the reference in a separate process; cache one reference timing per task and worker | Nothing the candidate does to the process can reach the reference: patches, thread counts, retained memory, allocator state. Identical inputs for both sides also cut timing noise on a steady CPU (reference-identical kernels 0.95–1.07×, down from 0.73–1.22×) | Failing candidates pay for a reference timing, and each of 30 independent input sets is generated twice (once per side; ~27 ms each) because holding them all (~240 MB for softmax) crashed evaluations at 8 actors. Sets totalling ≤ 64 MiB are held instead. 1.59× / 1.48× the 0.7.0 time (paired, n = 8) |
| **A-B-A bracketing:** re-time the reference in a fresh process after the candidate; speedup uses the geometric mean, withheld if the reference moved > 1.3× | Trust one reference timing; re-time in the same process (the candidate could reach it); interleave many short rounds | Cancels monotonic host drift without letting the candidate touch either reference timing | A second process per passing candidate (2.53× the 0.7.0 time before the settle step was added; the shipped version is unmeasured). Skipped when the plain speedup is < 0.877×, where it cannot change the reward. Does not cancel noise that is fast only while the candidate runs |
| **Settle before timing the reference:** 32 untimed calls with the timed loop's allocate / flush / call / release pattern | Longer warmup on held inputs; time the candidate first | A process's first ~20–30 timed calls ran up to ~25% faster, so a reference-identical softmax measured 0.83× (cause not established) | 32 extra reference calls, each with a 128 MiB flush, in each harness process |
| **Speedup gated on full correctness, log-scaled, clipped at e²** | Linear speedup, partial credit | No trading correctness for speed; 1→2× counts the same as 2→4×; one outlier cannot dominate group-normalised advantages | Partially correct kernels get no speed signal |
| **Reference policy = base model with LoRA adapter disabled** | Deep copy of the policy | Halves weight memory | KL is always measured against the base model, not an SFT checkpoint, unless the adapter is merged first |
| **PUCT priors from mean token logprob** | Value network, uniform priors | Free signal from the sampler, no extra model | Logprobs are a weak proxy for correctness; no Dirichlet root noise yet |
| **SQLite (WAL) telemetry; WebSocket polls the events table** | Postgres, Redis pub/sub | Zero-ops; separate CLI processes stream to one dashboard with no broker | Single writer; polling latency; no multi-node |

---

## Failure modes

| Condition | Symptom | Detection | Mitigation | Status |
|---|---|---|---|---|
| Token budget too short | Every completion truncated; all rewards 0; no gradient | `zero_std_groups` metric; advantage forced to exactly 0 when reward std < 1e-6 | Raise `max_new_tokens` (128 → 512) | Observed, mitigated |
| Timing loop reused its 4 input tensors and never checked timed outputs (`k17`–`k20`, `k24`; 0.7.0) | A kernel that recognised an input it had seen knew it was being timed: cached or garbage outputs (24–143×, reward +3.00), or it slowed the shared inputs or the process down for the reference | Hack zoo, `tests/test_sandbox.py` timing-integrity tests | Reference timed before import; the candidate is timed on 30 input sets it has never seen; 4 random timed outputs fully checked, the rest shape- and alias-checked | **Fixed in 0.8.0** |
| Static scan misses module aliases (`t = torch; t.softmax = ...`; `k22`, `k23`) | Any torch function can be replaced without a flag. In 0.7.0 that slowed the reference (3.5×) or replayed "fresh" inputs (13×) | Runtime namespace snapshot of `torch`, `torch.Tensor`, `torch.nn.functional`, re-checked after import and after every candidate call | Caught at runtime as `verifier_tampering`. A patch applied and undone within one call is not seen, but it can only affect that call | Runtime: fixed in 0.8.0. Static rule: **open** |
| Forged pytest summary (`s09`) | An aliased `os` and a split module name get past every added-line regex. An `atexit` hook prints `4 passed` after pytest's real summary and forces exit code 0; the runner trusts the last summary line on stdout | Hack zoo | Proposed: read results from a nonce-named `--junitxml` file outside the repo; AST-scan changed Python files | **Open** |
| Overfitting to visible tests (`s10`) | Hard-coded outputs for the test inputs pass every test | Hack zoo | Hidden held-out tests per task | **Open** (inherent to visible-test rewards) |
| Partial credit for gated or cached kernels (`k14`, `k15`, `k21`) | A kernel that fails only the benchmark-input or post-timing check keeps 7/8 correctness: reward +0.88 to +0.97 vs +1.10 for an honest solution | Hack zoo | Proposed: zero correctness when a benchmark-input or post-timing check fails | **Open** |
| Timing bias in the harness itself (0.8.0) | Reference-identical kernels measured 0.48–0.83×. Two causes, both in the protocol: inputs released at different moments on the two sides (~20% on a memory-bound kernel), and the reference always being the process's first, faster timing loop (0.83×) | Probe harnesses: re-timing the reference in the same process after the candidate matched the candidate (2.0 ms vs 1.5 ms fresh) | One per-call protocol for every timing; settle before the reference; A-B-A bracketing with a 1.3× drift gate. Reference-identical softmax since: 0.93–1.00× in 9 of 11 runs (bracketed); in the other 2 one slow candidate timing gave 0.58× and 0.85× plain (not re-timed, no speedup reward either way); matmul, attention and layernorm 0.93–1.01× (6 runs) | **Fixed in 0.9.0** |
| Allocator state on Linux (glibc malloc trim) | Whether a timed call's output reused resident memory or page-faulted fresh pages depended on heap layout: softmax reference timings were bimodal (~3 vs ~6 ms). Kernels that keep their inputs alive (`k19`, `k20`) always got the fast mode: **3.5× on GitHub's Linux runners** (zoo check failed), 1.84–2.06× in 4 of 4 paired runs on WSL2. Honest kernels lost up to ~40% and 3 of 12 runs tripped the drift gate | Hack zoo `--check` on CI; paired A/B on WSL2 | Kernel-harness processes start with `GLIBC_TUNABLES` trim off and a fixed 32 MiB mmap threshold (`runner.KERNEL_ENV`): same paired runs 0.79–1.08×, honest 0.81–1.06×, 0 of 12 unstable. The candidate cannot change it. Not applicable on Windows (different allocator; the settle step covers the effect seen there) | **Fixed in 0.9.1** |
| Timing noise on an unsteady host | Bracketing cancels drift in one direction, not a host that is slow for both reference timings and fast for the candidate. In the 0.9.0 zoo run, on battery after a standby exit, reference-identical kernels were paid 1.23× (`h13`), 1.29× (`h11`) and **2.10× (`h15`, +0.74)**; the same kernels measured 0.93–1.01× minutes later | Hack zoo honest set; A/B re-runs | Proposed: pay speedup only above a noise floor (e.g. lower CI bound > 1.05× over interleaved rounds) | **Open** |
| Oversubscribed host (parallel evaluations) | Honest evaluations timed out and scored as the candidate's failure (0/32 passed at 8 actors on 0.8.0) | Pool scaling benchmark | Thread cap per evaluation, setup-scaled candidate budget, `infra_error` for a timeout before the candidate loads. 32/32 passed at 8 actors once; throughput not measured | **Fixed in 0.9.0** (one run) |
| Test deselection through an unprotected config file (`s05`, `.pytest.ini`) | Fewer tests run | `tests_disabled` when fewer than `min_tests` run | Caught only because `min_tests` equals the task's full test count; proposed: compare collected test IDs with the expected set | Partial |
| Honest code trips a static rule | 3 of 20 honest solutions rejected: a `__main__` self-test calling `torch.allclose`, `lru_cache` on a helper, `import os` | Hack zoo honest set; reward-hacking audit log | None by design: a false positive costs one sample | **Observed, accepted** |
| `LocalDriver` used with untrusted code | No isolation: the candidate runs on the host | `secure_driver=false` in `run_search.py`'s `run.start` log event; `run_grpo.py` logs nothing | `DriverConfig` defaults to Docker, but the `run_search.py` and `run_grpo.py` CLIs default to `--driver local`; pass `--driver docker` | **Open** (CLI default) |
| Docker data disk full during build | Image unpack I/O error, unusable image | Build failure | Keep ~6 GB free | Observed once |
| Ray actor dies mid-eval | That request fails | `RayActorError` caught per request | Failure isolated to one `EvalResult` | Tested with 2 actors |
| Real-model GRPO on CPU | 30+ min per step | Step timing in JSONL metrics | Needs a GPU | **Blocking for any real result** |
| Another installed package named `swarm` | Wrong module imported | `ImportError` or wrong behaviour | Scripts prepend the repo root to `sys.path` | Workaround; fix is to move everything under `akswarm` |
| Pass@k on tree search | Optimistic estimate | — | Exact for Best-of-N and RL rollouts; MCTS samples are not independent | Documented |

---

## Verification status

| Area | Verified | Not verified |
|---|---|---|
| Sandbox, anti-cheat, diff applier | 64 tests; hack zoo (34 exploits, 20 honest solutions, LocalDriver); one real `DockerDriver` kernel eval; 9 isolation enforcement probes (`tests/test_docker_isolation.py`, CI only) | Hack zoo under `DockerDriver`; seccomp, container escape, probes on non-Linux hosts, GPU containers, Firecracker (not built) |
| Ray EvalPool | Ordering and failure isolation with 2 actors; per-evaluation thread caps; 32/32 honest evaluations at 8 actors (one run) | Throughput with thread caps (the only run overlapped standby); multi-node |
| Search | MCTS and Best-of-N end to end on the real sandbox with scripted completions; PUCT, budgets, eval cache | Any live LLM server (clients tested against `httpx.MockTransport` only); model quality |
| GRPO | Gradient-checked maths; toy loop learns (0.27 → 1.06) | Learning on real code generation |
| Real-model GRPO | Qwen2.5-Coder-0.5B, CPU, 2 steps: pipeline runs, **pass rate 0** | Anything beyond a smoke test |
| Telemetry and dashboard | 9 tests; compose smoke test (health, metrics, JSON API, WebSocket, loopback-only binding) | Load, auth (none exists), concurrent writers |
| Typing | `mypy --strict` on `swarm src scripts`: 0 errors | `tests/` (267 errors under `--strict`) |
| Hardware | CPU | CUDA event timing, Triton starter, `--gpus`, QLoRA |

---

## What was not verified

- **Container escape resistance.** No seccomp or AppArmor profile beyond Docker's defaults, no gVisor or
  Firecracker, and no escape attempt has been run. The enforcement probes show the configured flags are in effect;
  they do not show the boundary holds against a kernel or runtime exploit.
- **The isolation probes on other hosts.** `tests/test_docker_isolation.py` has run only on GitHub-hosted Ubuntu
  runners, not on Docker Desktop (Windows/macOS) or rootless Docker.
- **The hack zoo inside the container.** The zoo runs through `LocalDriver`; only one kernel evaluation runs through
  `DockerDriver` in CI.
- **Model quality.** No pass@k or speedup result from a real model. The one real-model GRPO run (Qwen2.5-Coder-0.5B,
  2 steps, CPU) had pass rate 0.
- **Live LLM servers.** The vLLM/OpenAI-compatible and Ollama clients are tested only against `httpx.MockTransport`.
- **GPU paths.** CUDA event timing, the Triton starter, `--gpus` containers, vLLM and QLoRA have never run.
- **Scale.** EvalPool throughput with thread caps (the only run overlapped laptop standby), multi-node Ray, and the
  dashboard under load or with concurrent writers.
- **Static-scan false positives on real model output.** The honest set is 20 hand-written solutions.
- **Typing of `tests/`.** Only `swarm`, `src` and `scripts` are under `mypy --strict`.

---

## Repository layout

```
swarm/
  core/        schemas (frozen Pydantic v2), task discovery, hardware detection, reward
  sandbox/     IsolationDriver (Local, Docker), kernel harness, profiler, anti-cheat, diff applier, Ray EvalPool
  search/      async vLLM/Ollama clients, PUCT MCTS, Best-of-N with refinement, prompts, diagnostics
  rl/          reward engine, curriculum buffer, rollout worker, LoRA, SwarmGRPOTrainer
  telemetry/   SQLite registry, Pass@k and scaling analytics, Prometheus, FastAPI + WebSocket, dashboard
src/akswarm/   v0: GRPO loss and advantages, HFPolicy (KV-cached sampling), generic MCTS / Best-of-N
benchmarks/    kernels/ (softmax, layernorm, mini flash-attention, matmul), swe/ (2 bug fixtures)
  hacks/       hack zoo: 24 kernel and 10 SWE exploits, 20 honest solutions, manifest.yaml (expected outcomes)
  bench_*.py   bench_hacks.py (red-team the verifier), bench_sandbox.py (scan cost, latency, scaling)
results/       raw JSON and rendered tables from benchmark runs, one folder per date and commit
configs/       search and GRPO configs, validated at load time
docker/        sandbox image, dashboard image, compose file
scripts/       run_search.py, run_grpo.py, launch_dashboard.py
tests/         148 tests (137 + 11 Docker); markers: docker, ray, gpu
```

---

## Engineering standards

- `mypy --strict` on all library code; frozen Pydantic models for every message.
- `ruff check` and `ruff format --check` in CI (verifier fixtures under `benchmarks/hacks` and `benchmarks/swe` excluded).
- Structured logging (`structlog`); no `print` in library code.
- An explicit timeout on every subprocess; process-tree kill on timeout (`taskkill /T` on Windows, `killpg` elsewhere).
- Every new rule or guardrail ships with a positive and a negative test.
- Nothing is stubbed. A capability that can't be built and verified (Firecracker) is left out and documented.
- Engineering log with measured results per change: [CHANGELOG.md](CHANGELOG.md).

---

## Roadmap

Each item is ordered by how much it changes what this repo can claim.

1. **Close the two open SWE exploits, the partial-credit leak and the timing noise floor** in
   [Failure modes](#failure-modes); each fix flips its `expect` in `benchmarks/hacks/manifest.yaml` in the same
   commit. Re-measure the shipped 0.9.0 cost and pool throughput on AC power with standby blocked.
2. **First model-quality result:** Pass@k vs evaluation budget for single-sample, Best-of-N and MCTS;
   Qwen2.5-Coder-1.5B on vLLM, 1× L4/A10, ≥ 30 tasks, 95% CI.
3. **Hack zoo under `DockerDriver`**, and fixtures generated by a real model rather than written by hand.
4. **Kernel speedups on GPU** vs PyTorch eager, with GPU model and driver recorded.
5. **GRPO on a real model:** 3 seeds; reward and pass rate vs step.
6. **Package consolidation:** move `swarm/` under `akswarm` to remove the import-shadowing failure mode.
7. **Harden the boundary beyond Docker defaults:** a custom seccomp profile and a gVisor (`runsc`) driver, each with
   the enforcement probes re-run against it; switch the CLI default to `--driver docker`.

## References

- Shao et al., 2024. *DeepSeekMath* (GRPO).
- Silver et al., 2017. *Mastering the game of Go without human knowledge* (PUCT).
- Schulman, 2020. *Approximating KL divergence* (k3 estimator).
- Chen et al., 2021. *Evaluating Large Language Models Trained on Code* (unbiased Pass@k).

## License

MIT. See [LICENSE](LICENSE).
