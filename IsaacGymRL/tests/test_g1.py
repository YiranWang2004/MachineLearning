"""Run from IsaacGymRL with python -m unittest discover -s tests."""
import math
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
        self.history = config("G1_History_Walk_V2")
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

    def test_history_matches_t1(self):
        t1 = config("T1")
        history = self.history
        self.assertEqual(history["env"], t1["env"])
        self.assertEqual(history["env"]["num_observations"], 10 * 34 + 25)
        for key in ("control", "init_state", "rewards"):
            self.assertEqual(history[key], self.walk[key])
        for key in ("file", "file2", "base_name", "foot_names"):
            self.assertEqual(history["asset"][key], self.walk["asset"][key])
        for key in ("commands", "algorithm", "randomization", "terrain", "sim", "noise", "normalization"):
            self.assertEqual(history[key], t1[key], key)
        self.assertEqual(history["rewards"]["scales"], t1["rewards"]["scales"])
        self.assertEqual(self.kick["rewards"]["scales"], config("T1_Ball")["rewards"]["scales"])
        self.assertIsNone(history["basic"]["checkpoint"])

    def test_g1_plus_pelvis_and_mass(self):
        for cfg in (self.walk, self.history, self.kick):
            self.assertEqual(cfg["asset"]["base_name"], "pelvis")
            self.assertEqual(cfg["asset"]["disturbance_body"], "waist_yaw_link")
            self.assertEqual(cfg["randomization"]["base_mass"]["range"], [0.8, 1.2])
            self.assertEqual(cfg["randomization"]["other_mass"]["range"], [0.98, 1.02])
        self.assertTrue(self.kick["asset"]["kick_direction_in_pelvis_frame"])
        for file in self.files:
            root = ET.parse(ROOT / file)
            self.assertEqual(root.getroot().get("name"), "G1Plus_locomotion")
            mass = sum(float(node.get("value")) for node in root.findall("link/inertial/mass"))
            self.assertAlmostEqual(mass, 35.312059651)
            imu = root.find("joint[@name='imu_in_pelvis_joint']")
            self.assertEqual(imu.find("parent").get("link"), "pelvis")
            self.assertEqual(imu.find("origin").get("xyz"), "0.04525 0 -0.08339")
            self.assertEqual(imu.find("origin").get("rpy"), "0 0 0")
            waist = root.find("joint[@name='base_waist_yaw_joint']")
            self.assertEqual(waist.find("parent").get("link"), "pelvis")
            self.assertEqual(waist.find("axis").get("xyz"), "0 0 1")

    def test_g1_plus_drives(self):
        control = self.walk["control"]
        self.assertEqual(control["armature"], {
            "waist_yaw": 0.01017, "hip_pitch": 0.0251, "hip_roll": 0.0251,
            "hip_yaw": 0.01017, "knee": 0.0251, "ankle": 0.0036,
        })
        omega = 2 * math.pi * 10
        for key, inertia in control["armature"].items():
            self.assertAlmostEqual(control["stiffness"][key], inertia * omega**2, places=6)
            self.assertAlmostEqual(control["damping"][key], 4 * inertia * omega, places=6)
        self.assertEqual(control["torque_clipping"], [77] + [121, 121, 77, 121, 61.5, 61.5] * 2)

    def test_training_collisions(self):
        for cfg in (self.walk, self.kick, self.history):
            self.assertEqual(cfg["asset"]["self_collisions"], -1)
        for file in self.files:
            root = ET.parse(ROOT / file)
            colliding = {link.get("name") for link in root.findall("link") if link.find("collision") is not None}
            self.assertEqual(colliding, {"pelvis", "torso_link"} | {
                f"{side}_{joint}_link" for side in ("left", "right")
                for joint in ("hip_pitch", "hip_roll", "hip_yaw", "knee", "ankle_roll")
            })
            pelvis = root.find("link[@name='pelvis']/collision")
            self.assertEqual(pelvis.find("origin").get("xyz"), "0 0 -0.08")
            self.assertEqual(pelvis.find("geometry/sphere").get("radius"), "0.07")
            self.assertIsNotNone(root.find("link[@name='torso_link']/collision/geometry/box"))
            for side in ("left", "right"):
                mesh = root.find(f"link[@name='{side}_knee_link']/collision/geometry/mesh")
                self.assertEqual(mesh.get("scale"), "1 1 0.8")

    def test_joint_order_and_control(self):
        control = self.kick["control"]
        expected = ["base_waist_yaw_joint"] + [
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
            self.assertEqual([float(j.find("limit").get("velocity")) for j in joints],
                             [34.9] + [22.1, 22.1, 34.9, 22.1, 34.1, 34.1] * 2)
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
            # MuJoCo otherwise fuses the pelvis to the world, losing its mass and
            # turning the adjacent hip joints into spurious world contacts.
            path = ROOT / file
            robot = ET.parse(path).getroot()
            robot.find("mujoco/compiler").set("meshdir", str(path.parent / "meshes"))
            robot.insert(0, ET.Element("link", name="world"))
            robot.insert(1, ET.fromstring(
                '<joint name="floating_base" type="floating"><parent link="world"/><child link="pelvis"/></joint>'
            ))
            model = mujoco.MjModel.from_xml_string(ET.tostring(robot, encoding="unicode"))
            self.assertEqual(model.nq, 7 + 13)
            self.assertAlmostEqual(model.body_mass.sum(), 35.312059651)
            self.assertAlmostEqual(model.body("pelvis").mass[0], 3.813)
            self.assertAlmostEqual(model.body("waist_yaw_link").mass[0], 17.127059651)
            data = mujoco.MjData(model)
            defaults = self.walk["init_state"]["default_joint_angles"]
            for i in range(1, model.njnt):
                name = model.joint(i).name
                data.joint(i).qpos[0] = next((v for k, v in defaults.items() if k in name), defaults["default"])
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
        self.history["basic"]["task"] = "G1_History_Walk_V2"
        original = deepcopy(self.history)
        apply_g1_stage(self.history, "1")
        self.assertEqual(self.history, original)
        apply_g1_stage(self.history, "2")
        original["rewards"]["use_swing_reward_scaling"] = True
        self.assertEqual(self.history, original)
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
