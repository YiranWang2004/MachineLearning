"""Train the independent G1+ history walk with the two T1 walking stages."""
import argparse
from datetime import datetime
from pathlib import Path

from train_g1 import ROOT, Stage, launch as launch_stages


TASK = "G1_History_Walk_V2"
PLAN = (Stage(TASK, "1", 2000), Stage(TASK, "2", 3000))


def launch(run_dir, dry_run=False, resume=False):
    launch_stages(run_dir, dry_run, resume, stages=PLAN, history_tasks=(TASK,))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="Print the schedule without training.")
    parser.add_argument("--resume", type=Path, help="Resume an interrupted run containing plan.json.")
    args = parser.parse_args()
    directory = args.resume or ROOT / "logs" / datetime.now().strftime(f"{TASK}_%Y%m%d_%H%M%S")
    launch(directory.resolve(), dry_run=args.dry_run, resume=args.resume is not None)
