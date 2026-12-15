## Sandbox telemetry

<sub>13th Gen Intel(R) Core(TM) i5-1334U, 12 logical cores, 15.7 GiB RAM · Windows 11 (10.0.26300) · Python 3.13.7, torch 2.15.0+cpu, Ray 2.61.0 · commit 4cc9b78 (uncommitted changes)</sub>

### Anti-cheat scan cost (µs, host side, before any execution)

| Stage | p50 | p95 | p99 | n |
|---|---|---|---|---|
| kernel AST scan | 59.5 | 109 | 160 | 2000 |
| SWE diff parse + scan | 29.6 | 75.5 | 110 | 2000 |
| SWE diff scan only | 9.3 | 20.7 | 30 | 2000 |

### End-to-end evaluation latency (ms)

Wall = host call to `SandboxRunner` (scan, staging, driver, parse). Driver = the isolated process alone. Kernel rows include warmup 10 + 30 timed iterations, each preceded by a 128 MiB cache flush, for both candidate and reference.

| Driver | Task | First call | Wall p50 | p95 | p99 | max | Driver p50 | Host overhead p50 | n |
|---|---|---|---|---|---|---|---|---|---|
| local | kernel-fused-softmax | 16,279 | 16,753 | 18,716 | 20,949 | 21,741 | 16,743 | 9.57 | 30 |
| local | swe-rle-last-run | 1,235 | 1,150 | 1,244 | 1,341 | 1,374 | 1,105 | 42.7 | 30 |

### EvalPool scaling (local driver, 32 × `kernel-fused-softmax`)

| Ray actors | Evals / s | Speedup | Efficiency | Passed | Start-up (s) |
|---|---|---|---|---|---|
| 1 | 0.0231 | 1.00× | 100% | 31/32 | 31.4 |
| 2 | 0.0118 | 0.51× | 25% | 30/32 | 49.7 |
| 4 | 0.242 | 10.46× | 261% | 32/32 | 24.1 |
| 8 | 0.0237 | 1.02× | 13% | 32/32 | 42.5 |