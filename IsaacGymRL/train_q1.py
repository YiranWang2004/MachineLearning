"""Launch Q1 history walk, independent kick pretraining, kick and full-body get-up."""
import argparse
from datetime import datetime
from pathlib import Path

from train_g1 import PLAN as G1_PLAN, ROOT, Stage, launch as launch_stages


PLAN = (
    Stage("Q1", "1", 2000),
    Stage("Q1", "2", 3000),
    Stage("Q1_WalkForKick", "1", 2000),
    Stage("Q1_WalkForKick", "2", 3000),
    *(phase._replace(task="Q1_Ball") for phase in G1_PLAN if phase.task == "G1_Ball"),
    Stage("Q1_Stand_Up", None, 10000),
)


def launch(run_dir, dry_run=False, resume=False):
    launch_stages(run_dir, dry_run, resume, stages=PLAN, history_tasks=("Q1",),
                  fresh_tasks=("Q1", "Q1_WalkForKick", "Q1_Stand_Up"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="Print the commands without creating a run.")
    parser.add_argument("--resume", type=Path, help="Directory containing plan.json from an earlier run.")
    args = parser.parse_args()
    directory = args.resume or ROOT / "logs" / datetime.now().strftime("Q1_%Y%m%d_%H%M%S")
    launch(directory.resolve(), dry_run=args.dry_run, resume=args.resume is not None)
