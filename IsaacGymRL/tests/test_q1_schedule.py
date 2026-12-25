import contextlib
import io
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from train_q1 import PLAN, launch


class Q1ScheduleTest(unittest.TestCase):
    @patch("train_g1.subprocess.run")
    def test_schedule_and_resume(self, run):
        def save(cmd, **kwargs):
            args = dict(arg[2:].split("=", 1) for arg in cmd if arg.startswith("--") and "=" in arg)
            folder = Path(args["log_dir"]) / "nn"
            folder.mkdir(parents=True, exist_ok=True)
            (folder / f"model_{args['max_iterations']}.pth").write_bytes(b"checkpoint")

        run.side_effect = save
        with TemporaryDirectory() as temp, contextlib.redirect_stdout(io.StringIO()):
            folder = Path(temp) / "run"
            launch(folder, dry_run=True)
            run.assert_not_called()
            self.assertFalse(folder.exists())
            launch(folder)
            self.assertEqual([stage.task for stage in PLAN],
                             ["Q1"] * 2 + ["Q1_WalkForKick"] * 2 + ["Q1_Ball"] * 12)
            self.assertEqual(PLAN[-1].stage, "6b")
            self.assertEqual(sum(stage.iterations for stage in PLAN), 32800)
            self.assertEqual(run.call_count, len(PLAN))
            previous = None
            for index, (stage, call) in enumerate(zip(PLAN, run.call_args_list), 1):
                cmd = call.args[0]
                self.assertEqual("--history" in cmd, stage.task == "Q1")
                checkpoint = [a for a in cmd if a.startswith("--checkpoint=")]
                self.assertEqual(checkpoint, [] if index in (1, 3) else [f"--checkpoint={previous}"])
                self.assertIn(f"--stage={stage.stage}", cmd)
                if index == len(PLAN):
                    before_last = previous
                previous = Path(next(a.split("=", 1)[1] for a in cmd if a.startswith("--log_dir=")))
                previous = previous / "nn" / f"model_{stage.iterations}.pth"
            run.reset_mock()
            launch(folder, resume=True)
            run.assert_not_called()
            previous.unlink()
            launch(folder, resume=True)
            run.assert_called_once()
            self.assertIn(f"--checkpoint={before_last}", run.call_args.args[0])
            partial = previous.with_name("model_100.pth")
            previous.rename(partial)
            launch(folder, resume=True)
            self.assertIn("--start_iteration=100", run.call_args.args[0])
            self.assertIn(f"--checkpoint={partial}", run.call_args.args[0])
