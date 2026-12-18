"""Run from IsaacGymRL with python -m unittest discover -s tests."""
from pathlib import Path
import unittest
import xml.etree.ElementTree as ET

import yaml


ROOT = Path(__file__).resolve().parents[1]


def config(task):
    return yaml.safe_load((ROOT / "envs" / (task + ".yaml")).read_text())


class G1Test(unittest.TestCase):
    def setUp(self):
        self.walk = config("G1")
        self.kick = config("G1_Ball")
        self.files = [self.walk["asset"]["file"], self.walk["asset"]["file2"]]
        self.files.extend(self.kick["asset"]["files"][1:])

    def test_policy_transfer(self):
        walk, kick = self.walk["env"], self.kick["env"]
        self.assertEqual(walk["history_size"], 1)
        self.assertEqual(walk["num_base_observations"] + walk["num_last_observations"], 62)
        for env in (walk, kick):
            self.assertEqual(env["num_observations"], 62)
            self.assertEqual(env["num_privileged_obs"], 16)
            self.assertEqual(env["num_actions"], 14)
        self.assertEqual(self.walk["init_state"], self.kick["init_state"])
        self.assertEqual(self.walk["control"], self.kick["control"])
        self.assertEqual(self.walk["asset"]["file"], self.kick["asset"]["files"][0])

    def test_joint_order_and_control(self):
        control = self.kick["control"]
        expected = ["waist_yaw_joint"] + [
            f"{side}_{joint}_joint"
            for side in ("left", "right")
            for joint in ("hip_pitch", "hip_roll", "hip_yaw", "knee", "ankle_pitch", "ankle_roll")
        ]
        for file in self.files:
            root = ET.parse(ROOT / file)
            links = {link.get("name") for link in root.findall("link")}
            children = {child.get("link") for child in root.findall("joint/child")}
            self.assertEqual(links - children, {self.kick["asset"]["base_name"]})
            joints = root.findall("joint[@type='revolute']")
            self.assertEqual([j.get("name") for j in joints], expected)
            self.assertEqual([float(j.find("limit").get("effort")) for j in joints], control["torque_clipping"])
            for joint in expected:
                for gains in ("stiffness", "damping", "armature"):
                    self.assertEqual(sum(key in joint for key in control[gains]), 1)
            for mesh in root.findall(".//mesh"):
                self.assertTrue((ROOT / file).parent.joinpath(mesh.get("filename")).is_file())

    def test_foot_geometry(self):
        asset = self.kick["asset"]
        self.assertEqual(asset["feet_edge_pos"], self.walk["asset"]["feet_edge_pos"])
        for file, bias in zip(self.files, (None, 0, 0.015, -0.015)):
            root = ET.parse(ROOT / file)
            for foot in asset["foot_names"]:
                link = root.find(f"link[@name='{foot}']")
                shapes = link.findall("collision")
                if bias is None:
                    self.assertIsNotNone(link.find("collision/geometry/mesh"))
                    continue
                self.assertEqual(len(shapes), 2 if bias else 1)
                if bias:
                    self.assertEqual(float(shapes[1].find("origin").get("xyz").split()[1]), bias)
                center = [float(v) for v in shapes[0].find("origin").get("xyz").split()]
                size = [float(v) for v in shapes[0].find("geometry/box").get("size").split()]
                for edge in asset["feet_edge_pos"]:
                    for x, c, length in zip(edge, center, size):
                        self.assertAlmostEqual(abs(x - c), length / 2)
                    self.assertEqual(edge[2], asset["feet_sole_pos"][2])

    def test_loaded_assets(self):
        try:
            import mujoco
        except ImportError:
            self.skipTest("MuJoCo is optional for static configuration checks")
        for file in self.files:
            model = mujoco.MjModel.from_xml_path(str(ROOT / file))
            self.assertEqual(model.nq, 13)
            data = mujoco.MjData(model)
            defaults = self.walk["init_state"]["default_joint_angles"]
            for i in range(model.njnt):
                name = model.joint(i).name
                data.qpos[i] = next((v for k, v in defaults.items() if k in name), defaults["default"])
            mujoco.mj_forward(model, data)
            self.assertEqual(data.ncon, 0, file)
            left, right = [data.body(name).xpos for name in self.walk["asset"]["foot_names"]]
            self.assertAlmostEqual(left[1] - right[1], self.walk["rewards"]["feet_distance_ref"], places=4)
            z = -left[2] - self.walk["asset"]["feet_sole_pos"][2]
            self.assertAlmostEqual(z, 0.7846, places=4)
            self.assertGreater(self.walk["init_state"]["pos"][2], z)

    def test_manual_stages(self):
        from copy import deepcopy
        from utils.g1_stages import apply_g1_stage, KICK_STAGES, KICK_SIGMAS

        self.walk["basic"]["task"] = "G1"
        apply_g1_stage(self.walk, "2")
        self.assertTrue(self.walk["rewards"]["use_swing_reward_scaling"])
        self.kick["basic"]["task"] = "G1_Ball"
        stages = {}
        for stage in KICK_STAGES:
            cfg = deepcopy(self.kick)
            apply_g1_stage(cfg, stage)
            stages[stage] = cfg
            self.assertEqual(cfg["env"], self.kick["env"])
        self.assertEqual(stages["1"], self.kick)
        self.assertEqual(stages["2"]["noise"]["ball_pos_noise_x"]["range"][0], 0.03)
        self.assertEqual(
            [stages[k]["rewards"]["ball_parameters"]["target_sole_yaw_sigma"] for k in ("2", "3a", "3b", "3c")],
            [1, 0.5, 0.25, 0.1],
        )
        self.assertEqual(stages["3d"]["rewards"]["scales"]["ball_sole_yaw"], 5)
        self.assertEqual(stages["4a"]["rewards"]["ball_parameters"]["kick_direction_sigma_range"], 0.75)
        self.assertEqual(stages["4b"]["rewards"]["ball_parameters"]["kick_direction_sigma_range"], 0.5)
        for stage in ("5", "6a", "6b"):
            for sigma in KICK_SIGMAS:
                cfg = deepcopy(self.kick)
                apply_g1_stage(cfg, stage, sigma)
                ball = cfg["rewards"]["ball_parameters"]
                self.assertEqual(ball["kick_direction_sigma_range"], sigma)
                self.assertEqual(ball["kick_direction_sigma_just_hit"], 0.5)
                self.assertEqual(cfg["rewards"]["scales"]["ball_sole_yaw"], 0)
        self.assertAlmostEqual(stages["6a"]["rewards"]["ball_parameters"]["heavy_ball"], 1e-5)
        self.assertEqual(stages["6b"]["rewards"]["ball_parameters"]["ball_distance_offset"], 0.83)
        self.assertEqual(stages["6b"]["commands"]["random_ball_reset"], [0.01, 0.02, 0.02])
        with self.assertRaises(ValueError):
            apply_g1_stage(self.kick, "2", 0.05)
        with self.assertRaises(ValueError):
            apply_g1_stage(self.walk, "6b")
