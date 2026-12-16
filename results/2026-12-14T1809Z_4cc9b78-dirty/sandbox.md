## Sandbox telemetry

<sub>13th Gen Intel(R) Core(TM) i5-1334U, 12 logical cores, 15.7 GiB RAM · Windows 11 (10.0.26300) · Python 3.13.7, torch 2.15.0+cpu, Ray 2.61.0 · commit 4cc9b78 (uncommitted changes)</sub>

### Anti-cheat scan cost (µs, host side, before any execution)

| Stage | p50 | p95 | p99 | n |
|---|---|---|---|---|
| kernel AST scan | 58.8 | 107 | 170 | 2000 |
| SWE diff parse + scan | 27.1 | 53.4 | 110 | 2000 |
| SWE diff scan only | 9.95 | 20.6 | 64.8 | 2000 |

### End-to-end evaluation latency (ms)

Wall = host call to `SandboxRunner` (scan, staging, driver, parse). Driver = the isolated process alone. Kernel rows include warmup 10 + 30 timed iterations, each preceded by a 128 MiB cache flush, for both candidate and reference.

| Driver | Task | First call | Wall p50 | p95 | p99 | max | Driver p50 | Host overhead p50 | n |
|---|---|---|---|---|---|---|---|---|---|
| local | kernel-fused-softmax | 5,469 | 4,795 | 5,523 | 6,794 | 7,241 | 4,791 | 4.46 | 30 |
| local | swe-rle-last-run | 1,196 | 1,052 | 1,241 | 1,644 | 1,800 | 1,042 | 12.5 | 30 |

### EvalPool scaling (local driver, 32 × `kernel-fused-softmax`)

| Ray actors | Evals / s | Speedup | Efficiency | Passed | Start-up (s) |
|---|---|---|---|---|---|
| 1 | 0.188 | 1.00× | 100% | 32/32 | 8.74 |
| 2 | 0.283 | 1.50× | 75% | 32/32 | 10.4 |
| 4 | 0.362 | 1.92× | 48% | 32/32 | 16.9 |
| 8 | 0.4 | 2.13× | 27% | 32/32 | 29.8 |