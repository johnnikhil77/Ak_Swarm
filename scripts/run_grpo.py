"""Closed-loop RLVR (GRPO) training with sandbox-verified rewards, recorded to the run registry.

python scripts/run_grpo.py --toy --steps 2                 # wiring check: tiny random model, real sandbox rewards
python scripts/run_grpo.py --config configs/grpo_train.yaml --tasks all   # real model (DOWNLOADS weights from the HF Hub)
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(
    0, str(Path(__file__).resolve().parents[1])
)  # this repo wins over any other editable install of `swarm`

import argparse
import json
import sys

from swarm.core.tasks import load_all_tasks
from swarm.rl.config import GRPOTrainConfig, LoRASettings
from swarm.rl.trainer import SwarmGRPOTrainer
from swarm.sandbox.isolation import DockerDriver, LocalDriver
from swarm.sandbox.runner import SandboxRunner
from swarm.search.evaluators import RunnerEvaluator
from swarm.telemetry.db import RunRegistry
from swarm.telemetry.logs import configure_logging, get_logger
from swarm.telemetry.recorder import Telemetry


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/grpo_train.yaml")
    ap.add_argument("--db", default="telemetry.db")
    ap.add_argument("--out-dir", default="runs/grpo")
    ap.add_argument("--tasks", nargs="*", default=["kernel-fused-softmax"], help="task ids, or 'all'")
    ap.add_argument("--steps", type=int)
    ap.add_argument("--toy", action="store_true", help="tiny random model + toy tokenizer (pipeline check only)")
    ap.add_argument("--driver", choices=["local", "docker"], default="local")
    ap.add_argument("--image", default="akswarm-sandbox")
    ap.add_argument("--log-level", default="INFO")
    ap.add_argument("--console-logs", action="store_true")
    return ap.parse_args(argv)


def main(args: argparse.Namespace) -> int:
    configure_logging(args.log_level, json_output=not args.console_logs)
    log = get_logger("run_grpo")
    cfg = GRPOTrainConfig.from_yaml(args.config)
    all_tasks = {t.id: t for t in load_all_tasks()}
    ids = list(all_tasks) if args.tasks == ["all"] else args.tasks
    if args.toy:
        ids = ["kernel-fused-softmax"]
        cfg = cfg.model_copy(
            update={
                "device": "cpu",
                "prompts_per_step": 1,
                "group_size": 8,
                "max_prompt_tokens": 16,
                "max_new_tokens": 8,
                "lr": 3e-3,
                "beta": 0.0,
                "micro_batch_size": 8,
                "lora": LoRASettings(enabled=False),
            }
        )
    unknown = [i for i in ids if i not in all_tasks]
    if unknown:
        print(f"unknown task ids: {unknown}; available: {sorted(all_tasks)}", file=sys.stderr)
        return 2
    driver = LocalDriver() if args.driver == "local" else DockerDriver(args.image)
    if not driver.available():
        print(f"driver {args.driver!r} unavailable", file=sys.stderr)
        return 2
    if args.toy:
        from swarm.rl.toy import ToyTokenizer, build_toy_policy

        policy, tok = build_toy_policy(cfg.seed), ToyTokenizer()
    else:
        from swarm.rl.lora import load_policy

        policy, tok = load_policy(cfg)
    tel = Telemetry(RunRegistry(args.db))
    run_id = tel.start_run(
        "train", "grpo-toy" if args.toy else "grpo", {"args": vars(args), "train": json.loads(cfg.model_dump_json())}
    )
    trainer = SwarmGRPOTrainer(
        policy,
        tok,
        [all_tasks[i] for i in ids],
        RunnerEvaluator(SandboxRunner(driver)),
        cfg,
        out_dir=args.out_dir,
        listener=tel.train_listener(run_id),
    )
    log.info("run.start", run_id=run_id, tasks=ids, toy=args.toy, device=str(trainer.device))
    try:
        hist = trainer.train(args.steps)
        tel.finish_run(run_id, "completed", {"steps": len(hist), "final": hist[-1].model_dump()})
    except BaseException:
        tel.finish_run(run_id, "failed")
        raise
    print(json.dumps({"run_id": run_id, "db": args.db, "steps": [h.model_dump() for h in hist]}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main(parse_args()))
