from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from train_g1 import PLAN, launch
import train_g1_history_walk_v2 as history


class ScheduleTest(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.path = Path(temp.name) / "schedule"
        output = patch("train_g1.print")
        output.start()
        self.addCleanup(output.stop)

    @staticmethod
    def save_checkpoint(cmd, **kwargs):
        args = dict(arg[2:].split("=", 1) for arg in cmd if arg.startswith("--") and "=" in arg)
        folder = Path(args["log_dir"]) / "nn"
        folder.mkdir(parents=True, exist_ok=True)
        (folder / f"model_{args['max_iterations']}.pth").write_bytes(b"checkpoint")

    @patch("train_g1.subprocess.run")
    def test_independent_history_training_and_resume(self, run):
        run.side_effect = self.save_checkpoint
        history.launch(self.path)
        self.assertEqual(run.call_count, 2)
        first, second = [call.args[0] for call in run.call_args_list]
        for cmd, stage, iterations in ((first, 1, 2000), (second, 2, 3000)):
            self.assertIn("--task=G1_History_Walk_V2", cmd)
            self.assertIn("--history", cmd)
            self.assertIn(f"--stage={stage}", cmd)
            self.assertIn(f"--max_iterations={iterations}", cmd)
        self.assertFalse(any(s.startswith("--checkpoint=") for s in first))
        self.assertIn(f"--checkpoint={self.path}/01_G1_History_Walk_V2_1/nn/model_2000.pth", second)
        folder = self.path / "02_G1_History_Walk_V2_2" / "nn"
        (folder / "model_3000.pth").rename(folder / "model_500.pth")
        run.reset_mock()
        history.launch(self.path, resume=True)
        run.assert_called_once()
        resumed = run.call_args.args[0]
        self.assertIn("--start_iteration=500", resumed)
        self.assertIn(f"--checkpoint={folder}/model_500.pth", resumed)

    @patch("train_g1.subprocess.run")
    def test_chain(self, run):
        run.side_effect = self.save_checkpoint
        launch(self.path, dry_run=True)
        self.assertFalse(self.path.exists())
        run.assert_not_called()
        launch(self.path)
        self.assertEqual(run.call_count, len(PLAN))
        previous = None
        for i, (phase, call) in enumerate(zip(PLAN, run.call_args_list), 1):
            cmd = call.args[0]
            self.assertEqual([a for a in cmd if a.startswith("--checkpoint=")],
                             [f"--checkpoint={previous}"] if previous else [])
            self.assertIn(f"--stage={phase.stage}", cmd)
            self.assertIn(f"--max_iterations={phase.iterations}", cmd)
            if phase.sigma:
                self.assertIn(f"--kick_sigma={phase.sigma}", cmd)
            previous = self.path / f"{i:02d}_{phase.task}_{phase.stage}" / "nn" / f"model_{phase.iterations}.pth"
        run.reset_mock()
        launch(self.path, resume=True)
        run.assert_not_called()

    @patch("train_g1.subprocess.run")
    def test_resume_after_interruption(self, run):
        run.side_effect = subprocess.CalledProcessError(1, "train.py")
        with self.assertRaises(subprocess.CalledProcessError):
            launch(self.path)
        run.assert_called_once()
        folder = self.path / "01_G1_1" / "nn"
        folder.mkdir(parents=True)
        for name in ("model_900.pth", "model_1200.pth", "model_1300.pth.tmp"):
            (folder / name).write_bytes(b"checkpoint")
        run.reset_mock()
        run.side_effect = self.save_checkpoint
        launch(self.path, resume=True)
        cmd = run.call_args_list[0].args[0]
        self.assertIn("--start_iteration=1200", cmd)
        self.assertIn(f"--checkpoint={folder / 'model_1200.pth'}", cmd)

    @patch("train_g1.subprocess.run")
    def test_missing_final_checkpoint_stops_chain(self, run):
        with self.assertRaises(RuntimeError):
            launch(self.path)
        run.assert_called_once()
