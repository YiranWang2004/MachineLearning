"""Launch the G1 curriculum. Each stage gets a fresh Isaac Gym process."""
import argparse
from datetime import datetime
import json
from pathlib import Path
import shlex
import subprocess
import sys
from typing import NamedTuple, Optional


ROOT = Path(__file__).resolve().parent


class Stage(NamedTuple):
    task: str
    stage: Optional[str]
    iterations: int
    sigma: Optional[float] = None


# Initial budgets for 4096 environments, 24 rollout steps per PPO iteration.
PLAN = (
    Stage("G1", "1", 2000),
    Stage("G1", "2", 3000),
    Stage("G1_Ball", "1", 5000),
    Stage("G1_Ball", "2", 3000),
    Stage("G1_Ball", "3a", 1500),
    Stage("G1_Ball", "3b", 1500),
    Stage("G1_Ball", "3c", 2000),
    Stage("G1_Ball", "3d", 2000),
    Stage("G1_Ball", "4a", 1500),
    Stage("G1_Ball", "4b", 1500),
    Stage("G1_Ball", "5", 1500, 0.25),
    Stage("G1_Ball", "5", 2000, 0.20),
    Stage("G1_Ball", "6a", 1000, 0.20),
    Stage("G1_Ball", "6b", 300, 0.20),
)


def launch(run_dir, dry_run=False, resume=False, *, stages=PLAN, history_tasks=(), fresh_tasks=()):
    """Run one process per stage, optionally starting a new policy at task boundaries."""
    print(f"Run directory: {run_dir}", flush=True)
    print(f"Total PPO iterations: {sum(s.iterations for s in stages)}", flush=True)
    if not dry_run:
        plan_file = run_dir / "plan.json"
        plan = [stage._asdict() for stage in stages]
        if resume:
            if not plan_file.is_file() or json.loads(plan_file.read_text()) != plan:
                raise ValueError("Missing or incompatible training plan")
        else:
            run_dir.mkdir(parents=True)
            plan_file.write_text(json.dumps(plan, indent=2) + "\n")

    checkpoint = None
    for number, phase in enumerate(stages, 1):
        if phase.task in fresh_tasks and (number == 1 or stages[number - 2].task != phase.task):
            checkpoint = None
        name = f"{number:02d}_{phase.task}"
        if phase.stage is not None:
            name += f"_{phase.stage}"
        folder = run_dir / name
        target = folder / "nn" / f"model_{phase.iterations}.pth"
        completed = 0
        if resume:
            # Only look inside this stage. Model numbers restart in each process.
            saved = [
                (int(p.stem[6:]), p) for p in (folder / "nn").glob("model_*.pth")
                if p.stem[6:].isdigit() and p.stat().st_size
            ]
            if saved:
                completed, checkpoint = max(saved)
                if completed > phase.iterations:
                    raise ValueError(f"Unexpected checkpoint in {folder}")
                if completed == phase.iterations:
                    print(f"Completed {name}, skipping", flush=True)
                    continue

        cmd = [
            sys.executable, "-u", "train.py", "--headless=1",
            f"--task={phase.task}",
            f"--max_iterations={phase.iterations}", f"--log_dir={folder}",
        ]
        if phase.task in history_tasks:
            cmd.append("--history")
        if phase.stage is not None:
            cmd.append(f"--stage={phase.stage}")
        if phase.sigma is not None:
            cmd.append(f"--kick_sigma={phase.sigma}")
        if checkpoint is not None:
            cmd.append(f"--checkpoint={checkpoint}")
        if resume and folder.exists():
            cmd.append(f"--start_iteration={completed}")
        print(f"[{number}/{len(stages)}] {name} ({completed}/{phase.iterations})", flush=True)
        print(shlex.join(cmd), flush=True)
        if not dry_run:
            subprocess.run(cmd, cwd=ROOT, check=True)
            if not target.is_file() or not target.stat().st_size:
                raise RuntimeError(f"Stage did not produce {target}")
        checkpoint = target
    print(f"Final checkpoint: {checkpoint}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="Print the schedule without training.")
    parser.add_argument("--resume", type=Path, help="Resume an interrupted curriculum in this directory.")
    args = parser.parse_args()
    directory = args.resume or ROOT / "logs" / datetime.now().strftime("G1_%Y%m%d_%H%M%S")
    launch(directory.resolve(), dry_run=args.dry_run, resume=args.resume is not None)
