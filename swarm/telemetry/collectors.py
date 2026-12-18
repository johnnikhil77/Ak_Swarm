"""Prometheus exposition built from the registry at scrape time (so it is correct across processes)."""

from __future__ import annotations

from collections.abc import Iterator

from prometheus_client import CollectorRegistry, generate_latest
from prometheus_client.core import CounterMetricFamily, GaugeMetricFamily, HistogramMetricFamily, Metric

from swarm.telemetry.analytics import mean_pass_at_k
from swarm.telemetry.db import RunRegistry

SPEEDUP_BUCKETS = (0.5, 0.9, 1.0, 1.1, 1.5, 2.0, 4.0, 8.0)


class RegistryCollector:
    def __init__(self, db: RunRegistry) -> None:
        self.db = db

    def collect(self) -> Iterator[Metric]:
        q = self.db.query
        m = CounterMetricFamily("akswarm_evals", "Sandbox evaluations", labels=["source", "status"])
        for r in q("SELECT source, status, COUNT(*) n FROM evals GROUP BY source, status"):
            m.add_metric([r["source"], r["status"]], r["n"])
        yield m
        m = CounterMetricFamily("akswarm_hack_flags", "Reward-hacking guardrail flags", labels=["rule", "severity"])
        for r in q("SELECT rule, severity, COUNT(*) n FROM hacks GROUP BY rule, severity"):
            m.add_metric([r["rule"], r["severity"]], r["n"])
        yield m
        per_task: dict[str, tuple[int, int]] = {}
        g1 = GaugeMetricFamily("akswarm_pass_at_1", "Pass@1 (c/n over executed evaluations)", labels=["task"])
        for r in q("SELECT task_id, COUNT(*) n, SUM(passed) c FROM evals GROUP BY task_id"):
            per_task[r["task_id"]] = (r["n"], int(r["c"] or 0))
            g1.add_metric([r["task_id"]], (r["c"] or 0) / r["n"])
        yield g1
        gk = GaugeMetricFamily(
            "akswarm_mean_pass_at_k", "Mean unbiased Pass@k over tasks with >= k samples", labels=["k"]
        )
        for k in (1, 2, 4, 8):
            v = mean_pass_at_k(per_task, k)
            if v is not None:
                gk.add_metric([str(k)], v)
        yield gk
        g = GaugeMetricFamily("akswarm_kernel_best_speedup", "Best verified kernel speedup (x)", labels=["task"])
        for r in q("SELECT task_id, MAX(speedup) s FROM evals WHERE speedup IS NOT NULL GROUP BY task_id"):
            g.add_metric([r["task_id"]], r["s"])
        yield g
        sp = [r["speedup"] for r in q("SELECT speedup FROM evals WHERE speedup IS NOT NULL")]
        h = HistogramMetricFamily("akswarm_kernel_speedup", "Verified kernel speedup distribution (x)")
        buckets = [(str(b), float(sum(v <= b for v in sp))) for b in SPEEDUP_BUCKETS] + [("+Inf", float(len(sp)))]
        h.add_metric([], buckets, sum(sp))
        yield h
        d = q("SELECT COUNT(*) n, COALESCE(SUM(duration_s),0) s FROM evals")[0]
        yield CounterMetricFamily("akswarm_eval_duration_seconds_sum", "Total sandbox wall time", value=d["s"])
        yield CounterMetricFamily("akswarm_eval_duration_seconds_count", "Evaluations timed", value=d["n"])
        runs = GaugeMetricFamily("akswarm_runs", "Runs by kind and status", labels=["kind", "status"])
        for r in q("SELECT kind, status, COUNT(*) n FROM runs GROUP BY kind, status"):
            runs.add_metric([r["kind"], r["status"]], r["n"])
        yield runs
        t = GaugeMetricFamily("akswarm_train_reward_mean", "Latest GRPO mean reward", labels=["run"])
        for r in q(
            "SELECT run_id, metrics_json FROM train_steps WHERE (run_id, step) IN "
            "(SELECT run_id, MAX(step) FROM train_steps GROUP BY run_id)"
        ):
            import json

            t.add_metric([r["run_id"]], json.loads(r["metrics_json"])["reward_mean"])
        yield t


def render_metrics(db: RunRegistry) -> bytes:
    reg = CollectorRegistry(auto_describe=False)
    reg.register(RegistryCollector(db))
    return generate_latest(reg)
