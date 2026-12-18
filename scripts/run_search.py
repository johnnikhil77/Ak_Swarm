"""Run test-time search (MCTS / Best-of-N) on benchmark tasks and record everything to the run registry.

python scripts/run_search.py --dry-run --tasks kernel-fused-softmax          # no LLM needed
python scripts/run_search.py --config configs/search_mcts.yaml --tasks kernel-matmul   # live vLLM/Ollama
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(
    0, str(Path(__file__).resolve().parents[1])
)  # this repo wins over any other editable install of `swarm`

import argparse
import asyncio
import json
import sys

from swarm.core.schemas import Task
from swarm.core.tasks import load_all_tasks
from swarm.sandbox.isolation import DockerDriver, LocalDriver
from swarm.sandbox.runner import SandboxRunner
from swarm.search.best_of_n import BestOfNRefine
from swarm.search.client import build_client
from swarm.search.config import SearchConfig
from swarm.search.dryrun import dry_run_client
from swarm.search.evaluators import Evaluator, RunnerEvaluator
from swarm.search.mcts import MCTS
from swarm.telemetry.db import RunRegistry
from swarm.telemetry.logs import configure_logging, get_logger
from swarm.telemetry.recorder import Telemetry


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/search_mcts.yaml")
    ap.add_argument("--db", default="telemetry.db")
    ap.add_argument("--tasks", nargs="*", default=["kernel-fused-softmax"], help="task ids, or 'all'")
    ap.add_argument("--algorithm", choices=["mcts", "bon", "bon-refine"], default="mcts")
    ap.add_argument("--dry-run", action="store_true", help="scripted candidates, no LLM (pipeline check only)")
    ap.add_argument("--driver", choices=["local", "docker"], default="local")
    ap.add_argument("--image", default="akswarm-sandbox")
    ap.add_argument("--ray-actors", type=int, default=0, help="evaluate through N Ray actors (0 = local threads)")
    ap.add_argument("--iterations", type=int, help="override budget.max_iterations")
    ap.add_argument("--log-level", default="INFO")
    ap.add_argument("--console-logs", action="store_true")
    return ap.parse_args(argv)


async def run(args: argparse.Namespace) -> int:
    configure_logging(args.log_level, json_output=not args.console_logs)
    log = get_logger("run_search")
    cfg = SearchConfig.from_yaml(args.config)
    if args.iterations:
        cfg = cfg.model_copy(update={"budget": cfg.budget.model_copy(update={"max_iterations": args.iterations})})
    all_tasks = {t.id: t for t in load_all_tasks()}
    ids = list(all_tasks) if args.tasks == ["all"] else args.tasks
    unknown = [i for i in ids if i not in all_tasks]
    if unknown:
        print(f"unknown task ids: {unknown}; available: {sorted(all_tasks)}", file=sys.stderr)
        return 2
    driver = LocalDriver() if args.driver == "local" else DockerDriver(args.image)
    if not driver.available():
        print(
            f"driver {args.driver!r} unavailable (image {args.image!r} missing? build docker/Dockerfile.sandbox)",
            file=sys.stderr,
        )
        return 2
    runner = SandboxRunner(driver)
    pool = None
    evaluator: Evaluator
    if args.ray_actors:
        from swarm.sandbox.ray_pool import DriverConfig, EvalPool
        from swarm.search.evaluators import PoolEvaluator

        pool = EvalPool(DriverConfig(kind=args.driver, image=args.image), args.ray_actors)
        evaluator = PoolEvaluator(pool)
    else:
        evaluator = RunnerEvaluator(runner)
    tel = Telemetry(RunRegistry(args.db))
    run_id = tel.start_run(
        "search",
        f"{args.algorithm}{'-dry' if args.dry_run else ''}",
        {"args": vars(args), "search": json.loads(cfg.model_dump_json())},
    )
    log.info(
        "run.start",
        run_id=run_id,
        tasks=ids,
        algorithm=args.algorithm,
        driver=driver.name,
        secure_driver=driver.is_security_boundary,
    )
    summary: list[dict[str, object]] = []
    try:
        for tid in ids:
            task: Task = all_tasks[tid]
            client = dry_run_client(task) if args.dry_run else build_client(cfg.llm)
            if args.algorithm == "bon-refine":
                cfg_t = cfg.model_copy(
                    update={"best_of_n": cfg.best_of_n.model_copy(update={"rounds": max(cfg.best_of_n.rounds, 3)})}
                )
            else:
                cfg_t = cfg
            search: MCTS | BestOfNRefine
            if args.algorithm == "mcts":
                search = MCTS(client, evaluator, cfg_t, tel.search_listener(run_id, "mcts"))
            else:
                alg = "best_of_n" if args.algorithm == "bon" else "best_of_n_refine"
                search = BestOfNRefine(client, evaluator, cfg_t, tel.search_listener(run_id, alg))
            res = await search.run(task)
            await client.aclose()
            tel.record_search_result(run_id, res)
            row = {
                "task": tid,
                "solved": res.solved,
                "best_reward": round(res.best_reward, 3),
                "speedup": res.best_speedup,
                "evals": res.evals,
                "tokens": res.tokens,
                "seconds": round(res.seconds, 1),
                "stop": res.stop_reason,
            }
            summary.append(row)
            log.info("task.done", **row)
        tel.finish_run(run_id, "completed", {"tasks": summary})
    except BaseException:
        tel.finish_run(run_id, "failed", {"tasks": summary})
        raise
    finally:
        if pool:
            pool.shutdown()
    print(json.dumps({"run_id": run_id, "db": args.db, "results": summary}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(run(parse_args())))
