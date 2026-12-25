"""CPU checks for the G1+ SuperMimic path, without importing Isaac Gym."""

import unittest
import xml.etree.ElementTree as ET
from pathlib import Path
from types import SimpleNamespace

import torch

from utils.g1_supermimic.kinematics import ankles, inverse_rotate, rotate
from utils.g1_supermimic.model import State, integrate_robot, joint_network
from utils.g1_supermimic.replay import Replay, td_lambda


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
