"""CPU checks for the G1+ SuperMimic path, without importing Isaac Gym."""

import unittest
import xml.etree.ElementTree as ET
from pathlib import Path
from types import SimpleNamespace

import torch
import yaml

from utils.g1_stages import apply_g1_stage, KICK_STAGES
from utils.g1_supermimic.rewards import REAL_ONLY, Rewards
from utils.g1_supermimic.observations import observe
from utils.g1_supermimic.checkpoints import initialize_kick
from utils.model import ActorCritic

from utils.g1_supermimic.kinematics import ankles, inverse_rotate, rotate
from utils.g1_supermimic.model import JointWorld, State, integrate_robot, joint_network
from utils.g1_supermimic.replay import Replay, td_lambda
from utils.g1_supermimic.policy import (
    actor_targets, fit_actor, fit_values, path_gradient, update_policy, value_targets,
)


class KinematicsTest(unittest.TestCase):
    def test_state_snapshot_and_increment(self):
        env = SimpleNamespace(root_states=torch.randn(5, 13), ball_root_states=torch.randn(5, 13),
                              dof_pos=torch.randn(5, 13), dof_vel=torch.randn(5, 13))
        env.root_states[:, 3:7] = torch.nn.functional.normalize(env.root_states[:, 3:7], dim=-1)
        state = State.unpack(State.read(env))
        self.assertEqual(state.vel.shape, (5, 19))
        self.assertTrue(torch.allclose(rotate(state.quat, state.vel[:, 3:6]),
                                       env.root_states[:, 10:13], atol=1e-6))
        env.root_states.zero_()
        gravity = torch.tensor([0., 0., -1.]).expand(5, 3)
        self.assertTrue(torch.allclose(state.gravity(), inverse_rotate(state.quat, gravity)))
        dv = torch.zeros_like(state.vel, requires_grad=True)
        pos, quat, joints, _ = integrate_robot(state, dv, 0.02, 10)
        self.assertTrue(torch.allclose(pos, state.pos + state.vel[:, :3] * 0.02))
        self.assertTrue(torch.allclose(quat.norm(dim=-1), torch.ones(5)))
        self.assertTrue(torch.allclose(joints, state.joints + state.vel[:, 6:] * 0.02))
        (pos.sum() + joints.sum()).backward()
        self.assertTrue(torch.isfinite(dv.grad).all())
        output = joint_network(8, 16)(torch.randn(5, 8))
        self.assertEqual(output.shape, (5, 23))
        self.assertTrue((output[:, 19:22] == 0).all())

    def test_urdf_chain(self):
        path = Path(__file__).resolve().parents[1] / "resources/G1/G1Plus_locomotion.urdf"
        urdf = ET.parse(path)
        angles = torch.linspace(-0.4, 0.55, 13, dtype=torch.float64, requires_grad=True)
        pos = angles.new_tensor([0.1, 0.2, 0.81])
        quat = angles.new_tensor([0., 0., 0.6, 0.8])
        feet, q = ankles(pos, quat, angles)
        # Independent homogeneous matrix composition from the actual asset.
        for index, side in enumerate(("left", "right")):
            origin = pos
            rotation = angles.new_tensor([[0.28, -0.96, 0], [0.96, 0.28, 0], [0, 0, 1]])
            for i, name in enumerate(("hip_pitch", "hip_roll", "hip_yaw",
                                      "knee", "ankle_pitch", "ankle_roll")):
                joint = urdf.find(f"joint[@name='{side}_{name}_joint']")
                def vector(node, field):
                    return angles.new_tensor(list(map(float, joint.find(node).get(field).split())))
                origin = origin + rotation @ vector("origin", "xyz")
                axis = vector("axis", "xyz")
                for rv in (vector("origin", "rpy"), axis * angles[1 + index * 6 + i]):
                    x, y, z = rv.tolist()
                    skew = angles.new_tensor([[0, -z, y], [z, 0, -x], [-y, x, 0]])
                    rotation = rotation @ torch.matrix_exp(skew)
            self.assertTrue(torch.allclose(feet[index], origin))
            probe = angles.new_tensor([0.15, 0.02, -0.0354])
            self.assertTrue(torch.allclose(rotate(q[index], probe), rotation @ probe))
            self.assertTrue(torch.allclose(inverse_rotate(q[index], rotation @ probe), probe))
        feet.sum().backward()
        self.assertTrue(torch.isfinite(angles.grad).all())
        self.assertEqual(angles.grad[0].item(), 0)


class ReplayTest(unittest.TestCase):
    def test_ring_split_and_contact(self):
        replay = Replay(6, 16, "cpu")
        for t in range(10):
            slots = torch.arange(16)
            replay.add(state=slots + t * 100, contact=(slots == 4) & (t == 7),
                       boundary=slots == 3)
        rows = replay.sample(32, 4, split="validation")["state"]
        self.assertTrue((rows % 100 == 15).all())
        self.assertTrue((rows[1:] - rows[:-1] == 100).all())
        self.assertTrue((rows >= 400).all())
        hits = replay.sample(32, 4, split="fit", impact_ratio=1)
        self.assertTrue(hits["contact"][:-1].any(0).all())
        self.assertTrue((hits["state"] % 100 == 4).all())
        self.assertEqual(replay.latest(2)["state"][:, 0].tolist(), [800, 900])

    def test_returns_stop_at_terminal(self):
        r = torch.tensor([1., 2., 3.])
        result = td_lambda(r, torch.tensor([1., 0., 1.]), torch.ones(4),
                           gamma=1., lam=1.)
        self.assertEqual(result.tolist(), [3., 2., 4.])


def config(stage, task="G1_Ball"):
    with (Path(__file__).resolve().parents[1] / "envs" / (task + ".yaml")).open(encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    cfg["basic"]["task"] = task
    apply_g1_stage(cfg, stage)
    return cfg


class RewardTest(unittest.TestCase):
    def setUp(self):
        self.cfg = config("1")
        self.limits = torch.tensor([[-1., 1.]]).repeat(13, 1)
        self.reward = Rewards(self.cfg, torch.zeros(1, 13), self.limits, 0.02)
        z = torch.zeros(4)
        self.batch = dict(obs=torch.zeros(4, 62), priv=torch.ones(4, 16), phase=z,
                          filtered=torch.zeros(4, 3), moving=z + 1, counter=z, peak=z,
                          before=z, sole=z + 1, request=z + 100,
                          target=torch.tensor([[2., 0.]]).repeat(4, 1))
        self.batch["priv"][:, 15] = 0
        self.batch["obs"][:, 53] = 1
        self.batch["obs"][1, 51] = 1
        self.state = State(torch.tensor([[0., 0., 0.77]]).repeat(4, 1),
                           torch.tensor([[0., 0., 0., 1.]]).repeat(4, 1),
                           torch.zeros(4, 13), torch.zeros(4, 19),
                           torch.tensor([[0.3, 0., 0.11]]).repeat(4, 1),
                           torch.tensor([[1., 0., 0.], [1., 0., 0.], [-1., 0., 0.], [0., 0., 0.]]))
        self.raw = torch.zeros(4, 14)

    def step(self, history=None, prob=None):
        return self.reward.step(self.state, self.state, history or self.reward.start(self.batch),
                                self.raw, torch.zeros_like(self.raw),
                                torch.ones(4) if prob is None else prob,
                                self.batch, self.state.pos[:, 2])

    def test_curriculum_and_coverage(self):
        for stage in KICK_STAGES:
            cfg = config(stage)
            self.reward = Rewards(cfg, torch.zeros(1, 13), self.limits, 0.02)
            terms, _, _, _ = self.step()
            active = {k for k, v in cfg["rewards"]["scales"].items() if v}
            self.assertEqual(set(terms), active - REAL_ONLY)
            self.assertTrue(all(v.shape == (4,) and v.isfinite().all() for v in terms.values()))
            self.assertEqual("ball_sole_yaw" in terms, stage not in ("1", "5", "6a", "6b"))

    @staticmethod
    def ground(pos):
        return torch.zeros_like(pos[:, 2])

    def test_single_frame_walk(self):
        batch = dict(self.batch, angular=torch.zeros(4, 3), ground=torch.zeros(4),
                     commands=torch.tensor([[0., 0., 0.], [1., 0., 0.], [0., 1., 0.], [0., 0., 1.]]),
                     moving=torch.tensor([0., 1., 1., 1.]), offset=torch.zeros(4, 13),
                     last_raw=self.raw.clone())
        state = State.unpack(torch.cat(self.state[:4], -1))
        self.assertEqual(state.ball.numel(), 0)
        self.raw[:, -1] = 1.
        for stage in ("1", "2"):
            cfg = config(stage, "G1")
            r = Rewards(cfg, torch.zeros(1, 13), self.limits, 0.02)
            net = JointWorld(cfg, r.default, width=16, reach=None)
            nxt, hit = net(state, self.raw, self.ground)
            self.assertIsNone(hit)
            self.assertEqual(torch.cat(nxt, -1).shape, (4, 39))
            terms, _, h, _ = r.step(state, state, r.start(batch), self.raw, batch["last_raw"],
                                    hit, batch, state.pos[:, 2])
            self.assertEqual(set(terms), {k for k, v in cfg["rewards"]["scales"].items() if v} - REAL_ONLY)
            self.assertAlmostEqual(terms["tracking_lin_vel_x"][0].item(), 0.75 * 0.02 * 1.33)
            self.assertAlmostEqual(terms["tracking_ang_vel"][0].item(), 0.375 * 0.02 * 0.5)
            self.assertAlmostEqual(terms["gait_phase_factor"][0].item(), -0.001)
            obs, priv = observe(r, state, h, batch, self.raw, state.pos[:, 2], None, None, state.vel[:, 6:])
            torch.testing.assert_close(h.phase, batch["moving"] * 0.04)
            torch.testing.assert_close(obs[:, 6:9], batch["commands"])
            self.assertEqual(obs.shape, (4, 62))
            self.assertFalse(obs[0, 9:11].any())
            self.assertFalse(obs[:, 51:].any())
            self.assertFalse(priv[:, 14:].any())
            self.assertTrue((obs[:, 50] == 0.5).all())

    def test_policy_and_dynamics_transfer_are_independent(self):
        walk = JointWorld(config("1", "G1"), torch.randn(13) * 0.1, 32, None, context_dim=2)
        kick = JointWorld(self.cfg, torch.zeros(13), 32, 1., context_dim=2)
        source = ActorCritic(14, 62, 16)
        dest = ActorCritic(14, 62, 16)
        checkpoint = dict(model=source.state_dict(), task="G1",
                          world=walk.state_dict(), height_ref=walk.z_ref)
        old = {k: v.clone() for k, v in kick.state_dict().items()}
        critic = dest.critic[0].weight.detach().clone()
        initialize_kick("policy", checkpoint, dest, kick)
        torch.testing.assert_close(source.actor(self.batch["obs"]), dest.actor(self.batch["obs"]))
        torch.testing.assert_close(critic, dest.critic[0].weight)
        for key, tensor in kick.state_dict().items():
            torch.testing.assert_close(old[key], tensor)
        with self.assertRaises(ValueError):
            initialize_kick("dynamics", {"model": source.state_dict()}, dest, kick)
        initialize_kick("dynamics", checkpoint, dest, kick)
        context, raw = torch.randn(4, 2), torch.randn_like(self.raw)
        robot = State.unpack(torch.cat(self.state[:4], -1))
        reference = walk(robot, raw, self.ground, context)[0]
        predicted = kick(self.state, raw, self.ground, context)[0]
        for a, b in zip(reference[:4], predicted[:4]):
            torch.testing.assert_close(a, b, atol=3e-6, rtol=1e-5)
        self.assertFalse(kick.joint[0].weight[:, -12:].any())
        self.assertNotEqual(kick.joint[3].weight.data_ptr(), walk.joint[3].weight.data_ptr())

    def test_world_boundary(self):
        net = JointWorld(self.cfg, torch.zeros(1, 13), width=16, reach=1.)
        window = dict(state=torch.cat(self.state, -1).repeat(4, 1, 1),
                      action=self.raw.repeat(4, 1, 1),
                      boundary=torch.zeros(4, 4, dtype=torch.bool),
                      contact=torch.zeros(4, 4, dtype=torch.bool))
        window["boundary"][1, 0] = True
        window["contact"][0, 1] = True
        loss = net.loss(window, self.ground)
        window["state"] = window["state"].clone()
        window["state"][2:, 0] += 100
        torch.testing.assert_close(loss, net.loss(window, self.ground))
        loss.backward()
        self.assertTrue(all(p.grad.isfinite().all() for p in net.parameters()))
        window["boundary"][0] = True
        self.assertEqual(net.loss(window, self.ground).item(), 0)

    def test_rollout_backpropagates_through_world_and_rewards(self):
        net = JointWorld(self.cfg, torch.zeros(1, 13), width=16, reach=1.).requires_grad_(False)
        actor = torch.nn.Linear(62, 14)
        self.batch["offset"] = torch.zeros_like(self.state.joints)
        state = self.state
        h = self.reward.start(self.batch)
        obs = self.batch["obs"]
        last = self.raw
        actions, rewards, alive = [], [], []
        for _ in range(3):
            raw = actor(obs)
            nxt, logit = net(state, raw, self.ground)
            height = nxt.pos[:, 2]
            terms, survival, h, ball = self.reward.step(
                state, nxt, h, raw, last, logit.sigmoid(), self.batch, height)
            obs, _ = observe(self.reward, nxt, h, self.batch, raw, height,
                             ball, obs[:, 6:8] / 0.1, nxt.vel[:, 6:])
            actions.append(raw)
            rewards.append(sum(terms.values()))
            alive.append(survival)
            state, last = nxt, obs[:, 37:51]
        delta, _ = path_gradient(actions, rewards, alive, torch.zeros(4))
        self.assertTrue(delta.isfinite().all())
        self.assertGreater(delta[0].norm(), 0)
        self.assertTrue(all(p.grad is None for p in net.parameters()))

    def test_first_hit_direction_gate_and_expiry(self):
        miss = self.step(prob=torch.zeros(4))[0]
        self.assertFalse(miss["ball_kick_direction"].any())
        terms, _, h, _ = self.step()
        self.assertAlmostEqual(terms["ball_kick_direction"][0].item(), 0.2, places=6)
        self.assertLess(terms["ball_kick_direction"][2], 0)
        self.assertEqual(terms["ball_kick_direction"][3], 0)
        self.assertEqual(terms["ball_kick_velocity"][0], 0)
        self.assertEqual(terms["ball_kick_velocity_strong"][0], 0)
        self.assertAlmostEqual(terms["ball_kick_velocity_strong"][1].item(), 0.1, places=6)
        terms, _, h, _ = self.step(h)
        self.assertGreater(terms["ball_kick_velocity"][0], 0)
        for _ in range(10):
            terms, _, h, _ = self.step(h)
        self.assertFalse(terms["ball_kick_direction"].any())

    def test_g1_observation_layout_and_moving_target(self):
        self.batch["offset"] = torch.zeros_like(self.state.joints)
        last_ball = torch.full((4, 2), 0.42)
        self.raw[:, 1] = 3
        _, _, h, ball = self.step()
        obs, priv = observe(self.reward, self.state, h, self.batch, self.raw,
                            self.state.pos[:, 2], ball, last_ball, self.state.vel[:, 6:])
        self.assertEqual(obs.shape, (4, 62))
        self.assertEqual(priv.shape, (4, 16))
        torch.testing.assert_close(obs[:, 6:8], ball * 0.1)
        torch.testing.assert_close(obs[:, 37:51], self.raw.clamp(-2, 2))
        torch.testing.assert_close(obs[:, 51:54], self.batch["obs"][:, 51:54])
        torch.testing.assert_close(obs[:, 54:56], self.state.speed[:, :2] * 0.1)
        torch.testing.assert_close(obs[:, 60:62], last_ball * 0.1)
        self.assertAlmostEqual(obs[0, 59].item(), (2 * 0.3 * 1.7)**0.5 * 0.1)
        moved = self.state._replace(ball=self.state.ball + torch.tensor([1.7, -1., 0.]))
        heading, speed = self.reward.command(moved, self.batch["target"])
        torch.testing.assert_close(heading, torch.full((4,), torch.pi / 2))
        torch.testing.assert_close(speed, torch.full((4,), 0.6**0.5))

    def test_finite_gradients_and_limits(self):
        self.raw[:, 0] = 2.25
        self.raw.requires_grad_()
        self.state.speed.requires_grad_()
        self.state.joints.requires_grad_()
        prob = torch.full((4,), 0.5, requires_grad=True)
        terms, _, _, _ = self.step(prob=prob)
        self.assertAlmostEqual(terms["actions_in_range"][0].item(), -0.005)
        self.assertAlmostEqual(terms["action_pos_limits"][0].item(), -0.02)
        sum(terms.values()).sum().backward()
        for x in (prob, self.raw, self.state.speed, self.state.joints):
            self.assertTrue(x.grad.isfinite().all())
        self.assertGreater(prob.grad[0], 0)
        self.assertLess(prob.grad[2], 0)
        self.assertLess(self.raw.grad[0, 0], 0)


class PolicyTest(unittest.TestCase):
    def test_combined_update(self):
        actor = torch.nn.Linear(62, 14)
        imagined = torch.nn.Linear(78, 1)
        critic = torch.nn.Linear(78, 1)
        model = SimpleNamespace(actor=actor, critic=critic, logstd=torch.full((1, 14), -2.))
        opts = [torch.optim.Adam(net.parameters(), lr=0.0003) for net in (actor, imagined, critic)]
        obs = torch.randn(2, 8, 62)
        priv = torch.randn(2, 8, 16)
        mu = actor(obs).detach()
        real = dict(obs=obs, priv=priv, action=mu + torch.randn_like(mu) * 0.1, mean=mu,
                    reward=torch.randn(2, 8), done=torch.zeros(2, 8, dtype=torch.bool))
        frames, actions = [obs[0]], []
        for _ in range(2):
            actions.append(actor(frames[-1]))
            frames.append(torch.cat((frames[-1][:, :48], actions[-1]), -1))
        reward = -torch.stack(actions).square().sum(-1)
        stats = update_policy(model, imagined, opts, real, obs[-1], priv[-1],
                              torch.stack(frames), torch.zeros(3, 8, 16), actions,
                              reward, torch.ones_like(reward))
        self.assertTrue(all(value.isfinite() for value in stats.values()))
        self.assertGreater(stats["path_grad"], 0)
        self.assertTrue(all(opt.state for opt in opts))

    def test_path_credit_and_terminal(self):
        first = torch.ones(2, 1, requires_grad=True)
        second = 2 * first
        reward = torch.stack((first[:, 0], second[:, 0]))
        alive = torch.tensor([[1., 0.], [1., 1.]])
        direction, ret = path_gradient([first, second], reward, alive, second[:, 0] * 3)
        self.assertAlmostEqual(ret.item(), 1 + 0.99 + 3 * 0.99**2, places=5)
        self.assertAlmostEqual(direction[0, 0, 0].item(), ret.item() - 0.5, places=5)
        self.assertEqual(direction[0, 1, 0].item(), 0.5)
        self.assertEqual(direction[1, 1, 0].item(), 0)

    def test_regression_and_values(self):
        actor = torch.nn.Linear(62, 14)
        critic = torch.nn.Linear(78, 1)
        actor_opt = torch.optim.Adam(actor.parameters(), lr=3e-4)
        value_opt = torch.optim.Adam(critic.parameters(), lr=3e-4)
        obs = torch.zeros(1, 2, 62)
        mean = actor(obs).detach()
        real = dict(obs=obs, mean=mean, action=mean + 0.1)
        noise = torch.full((1, 14), 0.1)
        features = torch.zeros(2, 2, 78)
        target, advantage = value_targets(critic, features, torch.tensor([[1., -1.]]),
                                          torch.zeros(1, 2))
        x, y = actor_targets(obs, mean, torch.ones_like(mean), real, noise, advantage)
        self.assertTrue(torch.allclose(y[:2], mean[0] + 0.1 / 8))
        self.assertTrue((y[2] > mean[0, 0]).all())
        self.assertTrue((y[3] < mean[0, 1]).all())
        kl = fit_actor(actor, actor_opt, x, y, real, noise, epochs=1, batches=1)
        self.assertGreater(kl, 0)
        self.assertFalse(torch.equal(mean, actor(obs)))
        loss = fit_values(critic, value_opt, features, target, epochs=1, batches=1)
        self.assertTrue(loss.isfinite())
