"""Independent SuperMimic entry for G1 single-frame walking and G1_Ball."""

import argparse
import os
from pathlib import Path
import random

import yaml

from utils.g1_stages import KICK_SIGMAS, KICK_STAGES, apply_g1_stage


ROOT = Path(__file__).resolve().parent


# Sampling and optimization sizes from train_kick_supermimic.py.
SETTINGS = dict(width=512, replay_length=512, warmup_steps=64, model_only=40,
                window=4, batches=4, batch=2048, impact_ratio=0.005, rollouts=2048,
                horizon=10, reach=0.74)


def parse_config(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--task", choices=("G1", "G1_Ball"), required=True)
    p.add_argument("--stage", choices=KICK_STAGES, default="1")
    p.add_argument("--kick_sigma", type=float, choices=KICK_SIGMAS)
    p.add_argument("--checkpoint", type=Path, help="Source weights for transfer or resume")
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--transfer", choices=("policy", "dynamics"))
    mode.add_argument("--resume", action="store_true", help="Restore networks and optimizers of this task")
    p.add_argument("--num_envs", type=int)
    p.add_argument("--max_iterations", type=int)
    p.add_argument("--seed", type=int)
    p.add_argument("--sim_device")
    p.add_argument("--headless", type=int, choices=(0, 1), default=1)
    p.add_argument("--log_dir", type=Path)
    for name, default in SETTINGS.items():
        p.add_argument("--" + name, type=type(default), default=default)
    p.add_argument("--dry-run", action="store_true", help="Validate parameters without importing Isaac Gym")
    args = p.parse_args(argv)
    if args.task == "G1" and args.transfer:
        p.error("--transfer applies only to G1_Ball")
    if args.task == "G1_Ball" and not (args.transfer or args.resume):
        p.error("G1_Ball needs --transfer policy, --transfer dynamics, or --resume")
    if bool(args.transfer or args.resume) != bool(args.checkpoint):
        p.error("Use --checkpoint together with --transfer or --resume")
    if args.checkpoint and not args.checkpoint.is_file():
        p.error(f"Checkpoint does not exist: {args.checkpoint}")
    with (ROOT / "envs" / (args.task + ".yaml")).open(encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    basic = cfg["basic"]
    basic.update(task=args.task, headless=bool(args.headless), stage=args.stage,
                 transfer=args.transfer, resume=args.resume, kick_sigma=args.kick_sigma)
    for key in ("max_iterations", "sim_device", "seed"):
        if getattr(args, key) is not None:
            basic[key] = getattr(args, key)
    basic["rl_device"] = basic["sim_device"]
    if args.checkpoint:
        basic["checkpoint"] = str(args.checkpoint.resolve())
    if args.log_dir:
        basic["log_dir"] = str(args.log_dir.resolve())
    if args.num_envs is not None:
        cfg["env"]["num_envs"] = args.num_envs
    if cfg["env"]["num_envs"] < 16:
        p.error("At least 16 environments are needed for the 1/16 validation split")
    if basic["max_iterations"] < 1:
        p.error("--max_iterations must be positive")
    opt = cfg["supermimic"] = {name: getattr(args, name) for name in SETTINGS}
    if any(opt[name] <= 0 for name in ("width", "window", "batches", "batch", "rollouts", "horizon", "reach")):
        p.error("Network size, batch sizes, window, horizon and reach must be positive")
    if not 0 <= opt["impact_ratio"] <= 1 or opt["model_only"] < 0:
        p.error("Expect 0 <= impact_ratio <= 1 and model_only >= 0")
    steps = cfg["runner"]["horizon_length"]
    if opt["replay_length"] < max(steps, opt["window"] + 1) or opt["warmup_steps"] < opt["window"] + 1:
        p.error("Replay must hold the real rollout and warmup must cover a complete model window")
    try:
        apply_g1_stage(cfg, args.stage, args.kick_sigma)
    except ValueError as exc:
        p.error(str(exc))
    return cfg, args.dry_run


def main():
    cfg, dry_run = parse_config()
    basic = cfg["basic"]
    if dry_run:
        print(yaml.safe_dump({k: cfg[k] for k in ("basic", "env", "supermimic")}, sort_keys=False))
        return
    os.chdir(ROOT)
    import isaacgym  # Must precede torch.
    import numpy as np
    import torch

    from envs.g1 import G1, G1_Ball
    from utils.g1_supermimic.trainer import Trainer
    from utils.recorder import Recorder

    if basic["seed"] == -1:
        basic["seed"] = random.randrange(10000)
    random.seed(basic["seed"])
    np.random.seed(basic["seed"])
    torch.manual_seed(basic["seed"])
    env = {"G1": G1, "G1_Ball": G1_Ball}[basic["task"]](cfg)
    trainer = Trainer(env)
    recorder = Recorder(cfg)
    try:
        trainer.run(recorder)
    finally:
        recorder.writer.close()


if __name__ == "__main__":
    main()
