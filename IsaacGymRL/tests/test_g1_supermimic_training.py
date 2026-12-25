"""CPU training integration tests using a mutable stand-in for the Isaac Gym interface."""

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch

from train_g1_supermimic import parse_config
from utils.g1_supermimic.collector import Collector
from utils.g1_supermimic.delays import advance_ball, motor_input
from utils.g1_supermimic.rewards import Rewards
from utils.g1_supermimic.replay import Replay
from utils.g1_supermimic.trainer import Trainer
from utils.model import ActorCritic


class FakeEnv:
    device = "cpu"
    dt = 0.02

    def __init__(self, cfg):
        self.cfg = cfg
        self.num_envs = n = cfg["env"]["num_envs"]
        self.terrain = SimpleNamespace(type="plane", terrain_heights=lambda p: p[:, 2] * 0)
        self.common_step_counter = 0
        self.still_envs = torch.tensor([0])
        self.root_states = torch.zeros(n, 13)
        self.root_states[:, 6] = 1
        self.root_states[:, 2] = 0.78
        self.default_dof_pos = torch.zeros(1, 13)
        self.dof_pos_limits = torch.tensor([[-1., 1.]]).repeat(13, 1)
        self.default_dof_stiffness = torch.ones(13)
        self.default_dof_damping = torch.ones(13)
        self.dof_stiffness = torch.ones(n, 13)
        self.dof_damping = torch.ones(n, 13)
        self.base_mass_scaled = torch.zeros(n, 4)
        self.delay_steps = torch.arange(n) % 10
        self.delay_ball_pos = torch.arange(n) % 3
        self.obs = torch.zeros(n, 62)
        self.priv = torch.zeros(n, 16)
        self.last_raw_actions = torch.zeros(n, 14)
        for key in ("dof_pos", "dof_vel", "dof_pos_offset", "last_dof_targets", "dof_friction"):
            setattr(self, key, torch.zeros(n, 13))
        for key in ("commands", "filtered_lin_vel", "filtered_ang_vel", "ball_pos", "ball_pos_at_kick"):
            setattr(self, key, torch.zeros(n, 3))
        for key in ("gait_process", "filtered_height", "ball_kicked_counter", "ball_velocity_norm_at_kick",
                    "ball_vel_before_kick", "kick_sole_yaw_ratio", "request_changed"):
            setattr(self, key, torch.zeros(n))
        if cfg["basic"]["task"] == "G1_Ball":
            self.ball_root_states = torch.zeros(n, 13)
            self.ball_root_states[:, 0] = 0.32
            self.ball_root_states[:, 2] = 0.11
            self.buffered_global_ball_pos = self.ball_root_states[:, None, :3].repeat(1, 4, 1)
            self.ball_end_target = torch.tensor([[2., 0.]]).repeat(n, 1)
            self.changed_ball_vel = torch.zeros(n, dtype=torch.bool)
            self.reset_ball = torch.zeros_like(self.changed_ball_vel)
            self.ball_freeze_at_kick = torch.zeros_like(self.changed_ball_vel)

    def reset(self):
        return self.obs, {"privileged_obs": self.priv}

    def step(self, action):
        self.common_step_counter += 1
        self.obs[:, 0] += 0.01
        self.priv[:, 0] += 0.02
        self.last_raw_actions.copy_(action)
        self.gait_process += self.dt
        done = torch.zeros(self.num_envs, dtype=torch.bool)
        done[0] = True
        if hasattr(self, "ball_root_states"):
            self.request_changed += 1
            self.reset_ball[1] = True
            self.changed_ball_vel[2] = True
            self.ball_end_target[3, 1] += 0.1
            self.ball_kicked_counter[4] += 1
        return self.obs, torch.arange(self.num_envs).float(), done, {"privileged_obs": self.priv}


def delay_env(task):
    args = ["--task", task, "--num_envs", "16"]
    if task == "G1_Ball":
        args += ["--transfer", "policy", "--checkpoint", __file__]
    return FakeEnv(parse_config(args)[0])


class DelayTest(unittest.TestCase):
    def test_motor_matches_ten_substeps_and_carries_final_setpoint(self):
        for task in ("G1", "G1_Ball"):
            env = delay_env(task)
            env.default_dof_pos.fill_(0.1)
            r = Rewards(env.cfg, env.default_dof_pos, env.dof_pos_limits, env.dt)
            raw = torch.full((16, 14), 0.4)
            raw[:, 0] = 3.0
            raw[:, 13] = 0.8
            raw.requires_grad_()
            previous = torch.full((16, 13), -0.5, requires_grad=True)
            sample = dict(context=env.delay_steps[:, None].float() / 10,
                          offset=torch.full((16, 13), 0.05))
            command, target = motor_input(r, raw, sample, previous)
            current = previous
            targets = []
            for i in range(10):
                new = (0.15 + raw[:, :13].clamp(-2, 2)).clamp(-1., 1.)
                current = torch.where(env.delay_steps[:, None] == i, new, current)
                targets.append(current)
            torch.testing.assert_close(command[:, :13] + 0.15, torch.stack(targets).mean(0))
            torch.testing.assert_close(target, current)
            self.assertAlmostEqual(command[9, 13].item(), 0.5 if task == "G1" else 0.8)
            after, _ = motor_input(r, torch.zeros_like(raw), sample, target)
            torch.testing.assert_close(after[:, 1], 0.4 * env.delay_steps / 10)
            command[:, 1].sum().backward()
            torch.testing.assert_close(raw.grad[:, 1], 1 - env.delay_steps / 10)
            torch.testing.assert_close(previous.grad[:, 1], env.delay_steps / 10)

    def test_ball_indices_and_gradient_arrival(self):
        buffer = torch.arange(4.).view(1, 4, 1).repeat(3, 1, 3)
        index = torch.tensor([0, 1, 2])
        first = torch.full((3, 3), 4., requires_grad=True)
        for step in range(4):
            predicted = first if step == 0 else torch.full_like(first, 4. + step)
            buffer, observed = advance_ball(buffer, predicted, index)
            torch.testing.assert_close(observed[:, 0], index.float() + step + 1)
            grad = torch.autograd.grad(observed.sum(), first, retain_graph=True)[0]
            torch.testing.assert_close(grad[:, 0], (index + step == 3).float())

    def test_supervised_fit_uses_delayed_targets_and_preserves_exploration(self):
        env = delay_env("G1")
        env.cfg["supermimic"].update(width=16, batch=3, window=2, replay_length=8)
        trainer = Trainer(env)
        env.delay_steps.fill_(6)
        env.last_dof_targets.fill_(0.3)
        trainer.collector.collect(3)
        raw = trainer.replay.latest(3)["action"].clone()
        # Exactly one validation slot and one time window.
        expected = 0.6 * 0.3 + 0.4 * raw[:-1, -1:, :13].clamp(-1, 1)
        inputs = []
        handle = trainer.slow.joint[0].register_forward_pre_hook(
            lambda module, args: inputs.append(args[0][:, 36:49]))
        try:
            trainer.world_loss("validation")
        finally:
            handle.remove()
        torch.testing.assert_close(torch.stack(inputs), expected.expand(-1, 3, -1))
        torch.testing.assert_close(trainer.replay.latest(3)["action"], raw)

    def test_replay_owns_delay_state(self):
        env = delay_env("G1_Ball")
        env.last_dof_targets.fill_(0.35)
        env.ball_freeze_at_kick[0] = True
        env.ball_pos_at_kick.fill_(0.75)
        replay = Replay(4, 16, "cpu")
        collector = Collector(env, ActorCritic(14, 62, 16), replay)
        original = env.step

        def step(action):
            for field in (env.last_dof_targets, env.delay_steps, env.delay_ball_pos, env.ball_pos_at_kick,
                          env.buffered_global_ball_pos, env.ball_freeze_at_kick):
                field.zero_()
            return original(action)

        env.step = step
        collector.collect(2)
        batch = replay.latest(2)
        self.assertAlmostEqual(batch["context"][0, 9, -1].item(), 0.9)
        self.assertAlmostEqual(batch["last_target"][0, 0, 0].item(), 0.35)
        self.assertEqual(batch["ball_index"][0, 2].item(), 2)
        self.assertAlmostEqual(batch["ball_buffer"][0, 0, 0, 0].item(), 0.32)
        self.assertTrue(batch["frozen"][0, 0])
        self.assertEqual(batch["frozen_ball"][0, 0, 0], 0.75)
        self.assertEqual(batch["last_target"][1, 0, 0], 0)
        self.assertFalse(batch["frozen"][1, 0])

    def test_imagination_keeps_only_existing_freezes_without_resampling(self):
        env = delay_env("G1_Ball")
        # Only exercise the rollout here. Checkpoint transfer has its own tests.
        env.cfg["basic"].update(checkpoint=None, transfer=None)
        env.cfg["supermimic"].update(horizon=4, width=16, replay_length=8)
        env.ball_freeze_at_kick[3] = True
        env.ball_pos_at_kick[3, 0] = 0.7
        env.ball_kicked_counter[3] = 1
        env.ball_pos[:, 0] = 0.32
        env.buffered_global_ball_pos[:, :, 0] = torch.tensor([0.29, 0.30, 0.31, 0.32])
        trainer = Trainer(env)
        trainer.collector.collect(1)
        start = {k: v[0] for k, v in trainer.replay.latest(1).items()}
        commands = []

        def predict(state, action, terrain, context):
            commands.append(action)
            ball = state.ball + state.ball.new_tensor([0.01, 0., 0.])
            # Every unfrozen start gets a new hit on the first prediction.
            return state._replace(ball=ball), action.new_full((len(action),), 100.)

        trainer.slow = predict
        rng = torch.get_rng_state()
        obs, _, actions, _, _ = trainer.imagine(start)
        torch.testing.assert_close(torch.get_rng_state(), rng)
        # The fake robot is stationary and upright. The common sole offset
        # cancels when comparing the observed ball x with a frozen reference.
        expected = torch.tensor([[0.30, 0.31, 0.32], [0.31, 0.32, 0.33],
                                 [0.32, 0.33, 0.34], [0.33, 0.34, 0.35]])
        torch.testing.assert_close((obs[1:, :3, 6] - obs[1:, 3:4, 6]) / 0.1, expected - 0.7)
        torch.testing.assert_close(obs[1:, 3, 6], obs[1, 3, 6].expand(4))
        torch.testing.assert_close(obs[2:, :, 60:62], obs[1:-1, :, 6:8])
        self.assertGreater(obs[1, 3, 59], obs[-1, 3, 59])  # Range follows physical ball.
        previous = start["last_target"]
        for i, raw in enumerate(actions):
            target = raw[:, :13].clamp(-1, 1)
            ratio = env.delay_steps[:, None] / 10
            torch.testing.assert_close(commands[i][:, :13], ratio * previous + (1 - ratio) * target)
            torch.testing.assert_close(obs[i + 1, :, 37:51], raw.clamp(-2, 2))
            previous = target


class TrainingTest(unittest.TestCase):
    def test_train_transfer_and_resume(self):
        def train(args):
            cfg, _ = parse_config(args + ["--num_envs", "16", "--max_iterations", "2"])
            cfg["runner"]["horizon_length"] = 4
            cfg.setdefault("supermimic", {}).update(
                reach=1., width=16, warmup_steps=5, replay_length=10, model_only=0,
                batch=8, batches=1, window=2, impact_ratio=0.25, rollouts=8, horizon=3)
            trainer = Trainer(FakeEnv(cfg))
            trainer.collector.collect(5)
            before = trainer.model.actor[0].weight.detach().clone()
            stats = trainer.step()
            self.assertTrue(all(torch.isfinite(torch.as_tensor(v)) for v in stats.values()))
            self.assertFalse(torch.equal(before, trainer.model.actor[0].weight))
            self.assertTrue(all(p.grad is None for p in trainer.slow.parameters()))
            return trainer

        old_threads = torch.get_num_threads()
        self.addCleanup(torch.set_num_threads, old_threads)
        torch.set_num_threads(1)
        with tempfile.TemporaryDirectory() as directory:
            walk = train(["--task", "G1"])
            ckpt = str(Path(directory) / "walk.pth")
            torch.save(walk.save(), ckpt)
            for mode in ("policy", "dynamics"):
                kick = train(["--task", "G1_Ball", "--transfer", mode, "--checkpoint", ckpt])
                path = str(Path(directory) / (mode + ".pth"))
                torch.save(kick.save(), path)
                resumed = train(["--task", "G1_Ball", "--resume", "--checkpoint", path])
                self.assertEqual(resumed.iteration, 2)

    def test_capture_and_boundaries(self):
        for task in ("G1", "G1_Ball"):
            env = delay_env(task)
            replay = Replay(16, 16, "cpu")
            collector = Collector(env, ActorCritic(14, 62, 16), replay)
            collector.collect(2)
            batch = replay.latest(2)
            self.assertEqual(batch["obs"][0, 0, 0], 0)
            self.assertEqual(batch["priv"][0, 0, 0], 0)
            self.assertAlmostEqual(batch["obs"][1, 0, 0].item(), 0.01)
            self.assertAlmostEqual(batch["phase"][1, 0].item(), 0.02)
            self.assertEqual(batch["done"][0].sum(), 1)
            self.assertEqual(batch["reward"][0, 1], 1)
            if task == "G1_Ball":
                self.assertTrue(batch["boundary"][0, :4].all())
                self.assertFalse(batch["boundary"][1, 2])
                self.assertTrue(batch["contact"][0, 4])
                self.assertFalse(batch["contact"][1, 4])
                self.assertEqual(batch["target"][0, 3, 1], 0)
            else:
                self.assertEqual(batch["boundary"][0].sum(), 1)
                self.assertFalse(batch["contact"].any())
