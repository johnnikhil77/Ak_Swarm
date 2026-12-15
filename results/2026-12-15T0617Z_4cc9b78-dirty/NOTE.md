# Note on this run

Harness: 0.9.0 before the settle step (bracketing, thread caps, phase deadline). The Windows event log shows the
laptop entering Modern Standby repeatedly while the EvalPool scaling section ran, so its evals/s figures are
**not usable**. Only the pass counts are cited (32/32 at 8 actors, 32/32 at 4, 31/32 at 1, 30/32 at 2); the
statuses of the 3 failures were not recorded. The latency section finished before the first standby.
