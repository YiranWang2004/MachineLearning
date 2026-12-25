"""Q1 V3 asset and policy interface checks."""
from pathlib import Path
import unittest
import xml.etree.ElementTree as ET


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "resources/Q1/urdf/q1_v3.urdf"
LEGS = [
    f"{side}_{part}_joint"
    for side in ("left", "right")
    for part in ("hip_pitch", "hip_roll", "hip_yaw", "knee", "ankle_pitch", "ankle_roll")
]
ARMS = [
    f"{side}_{part}_joint"
    for side in ("left", "right")
    for part in ("shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow")
]


class Q1Test(unittest.TestCase):
    def test_full_body(self):
        model = ET.parse(SOURCE)
        joints = model.findall("joint[@type='revolute']")
        self.assertEqual([j.get("name") for j in joints],
                         LEGS + ["waist_roll_joint", "waist_yaw_joint"] + ARMS)
        for joint in joints:
            name = joint.get("name")
            small = name in ARMS or "ankle" in name
            limit = joint.find("limit")
            self.assertEqual(float(limit.get("effort")), 22 if small else 36, name)
            self.assertEqual(float(limit.get("velocity")), 32 if small else 36, name)
        self.assertAlmostEqual(sum(float(m.get("value")) for m in model.findall("link/inertial/mass")),
                               16.917298, places=5)
        for mesh in model.findall(".//mesh"):
            file = SOURCE.parent / mesh.get("filename")
            self.assertTrue(file.is_file(), str(file))

    def test_waist_kinematics(self):
        try:
            import mujoco as mj
            import numpy as np
        except ImportError:
            self.skipTest("MuJoCo is optional for static configuration checks")
        full = mj.MjModel.from_xml_path(str(SOURCE))
        reduced = mj.MjModel.from_xml_path(str(SOURCE.with_name("Q1_locomotion.urdf")))
        self.assertAlmostEqual(full.body_mass.sum(), reduced.body_mass.sum(), places=5)
        self.assertEqual([reduced.joint(i).name for i in range(reduced.njnt)],
                         ["waist_yaw_joint", "waist_roll_joint"] + LEGS)
        for yaw, roll in [(0., 0.), (.35, -.15), (-.5, .2)]:
            frames = []
            for model in [full, reduced]:
                data = mj.MjData(model)
                data.joint("waist_roll_joint").qpos[0] = roll
                data.joint("waist_yaw_joint").qpos[0] = yaw
                if model is full:
                    for side, sign in [("left", 1), ("right", -1)]:
                        data.joint(f"{side}_shoulder_roll_joint").qpos[0] = sign * .18
                        data.joint(f"{side}_elbow_joint").qpos[0] = 1.4
                mj.mj_forward(model, data)
                torso = data.body("torso_link")
                rot = torso.xmat.reshape(3, 3).T
                relative = [rot @ (data.subtree_com[0] - torso.xpos)]
                for side in ("left", "right"):
                    for part in ("ankle_roll", "wrist_yaw"):
                        link = data.body(f"{side}_{part}_link")
                        relative.append(rot @ (link.xpos - torso.xpos))
                        relative.extend(rot @ link.xmat.reshape(3, 3))
                frames.append(relative)
            np.testing.assert_allclose(*frames, atol=1e-6)

    def test_locomotion_variants(self):
        full = ET.parse(SOURCE)
        for suffix, bias in [("Q1_locomotion", None), ("Q1_locomotion_feet_box", 0),
                             ("Ball_Q1_locomotion_feet_box_left_bias", .014),
                             ("Ball_Q1_locomotion_feet_box_right_bias", -.014)]:
            tree = ET.parse(SOURCE.with_name(suffix + ".urdf"))
            joints = tree.findall("joint[@type='revolute']")
            self.assertEqual([j.get("name") for j in joints],
                             ["waist_yaw_joint", "waist_roll_joint"] + LEGS)
            self.assertEqual(len(tree.findall("link/collision")), 16 if bias else 14)
            torso = tree.find("link[@name='torso_link']")
            self.assertEqual(len(torso.findall("collision/geometry/box")), 1)
            pelvis = tree.find("link[@name='pelvis']")
            self.assertEqual(len(pelvis.findall("collision/geometry/cylinder")), 1)
            self.assertAlmostEqual(float(pelvis.find("collision/origin").get("rpy").split()[0]), 1.57)
            for joint in tree.findall("joint[@type='fixed']"):
                name = joint.find("child").get("link")
                link = tree.find(f"link[@name='{name}']")
                original = full.find(f"link[@name='{name}']")
                self.assertIsNone(link.find("collision"), name)
                for prop in ("inertial", "visual"):
                    self.assertEqual([ET.tostring(node).strip() for node in link.findall(prop)],
                                     [ET.tostring(node).strip() for node in original.findall(prop)], name)
            for side in ("left", "right"):
                foot = tree.find(f"link[@name='{side}_ankle_roll_link']")
                shapes = foot.findall("collision")
                self.assertEqual(len(shapes), 2 if bias else 1)
                if bias is None:
                    self.assertIsNotNone(shapes[0].find("geometry/mesh"))
                    continue
                size = list(map(float, shapes[0].find("geometry/box").get("size").split()))
                center = list(map(float, shapes[0].find("origin").get("xyz").split()))
                self.assertAlmostEqual(center[2] - size[2] / 2, -.040)
                if bias:
                    self.assertEqual(float(shapes[1].find("origin").get("xyz").split()[1]), bias)

    def test_training_interfaces(self):
        import yaml
        from utils.g1_stages import apply_g1_stage

        configs = {}
        for task, obs, act, privileged in [
            ("Q1", 386, 15, 16), ("Q1_WalkForKick", 65, 15, 16),
            ("Q1_Ball", 65, 15, 16), ("Q1_Stand_Up", 73, 22, 38)
        ]:
            cfg = configs[task] = yaml.safe_load((ROOT / "envs" / (task + ".yaml")).read_text())
            cfg["basic"]["task"] = task
            env = cfg["env"]
            self.assertEqual((env["num_observations"], env["num_actions"], env["num_privileged_obs"]),
                             (obs, act, privileged))
            if "history_size" in env:
                self.assertEqual(env["history_size"] * env["num_base_observations"] + env["num_last_observations"], obs)
            self.assertEqual(cfg["sim"]["dt"] * cfg["control"]["decimation"], .02)
            self.assertFalse(cfg["runner"]["use_wandb"])
            asset, control = cfg["asset"], cfg["control"]
            files = asset["files"] if "files" in asset else [asset["file"], asset.get("file2", asset["file"])]
            for file in files:
                joints = ET.parse(ROOT / file).findall("joint[@type='revolute']")
                for j in joints:
                    for gains in ("stiffness", "damping"):
                        self.assertEqual(sum(k in j.get("name") for k in control[gains]), 1)
                if task == "Q1_Stand_Up":
                    self.assertEqual(control["joint_armature"], .004)
                else:
                    self.assertEqual(control["torque_clipping"], [float(j.find("limit").get("effort")) for j in joints])
                    self.assertEqual(control["armature"], dict.fromkeys(("waist", "hip", "knee", "ankle"), .04))
                    self.assertEqual(cfg["rewards"]["scales"]["waist_action"], -1)
        single, kick = configs["Q1_WalkForKick"], configs["Q1_Ball"]
        self.assertEqual(single["init_state"], kick["init_state"])
        for key, value in single["control"].items():
            self.assertEqual(kick["control"][key], value)
        for task in ("Q1", "Q1_WalkForKick"):
            for stage in ("1", "2"):
                apply_g1_stage(configs[task], stage)
                self.assertEqual(configs[task]["rewards"]["use_swing_reward_scaling"], stage == "2")
        apply_g1_stage(kick, "6b")
        self.assertEqual(kick["rewards"]["ball_parameters"]["ball_distance_offset"], .7)

    @staticmethod
    def stand_path():
        import yaml
        from utils.q1_support import load_support_path
        cfg = yaml.safe_load((ROOT / "envs/Q1_Stand_Up.yaml").read_text())
        commands = cfg["commands"]
        commands["support_path"] = ROOT / commands["support_path"]
        return cfg, load_support_path(commands)

    def test_getup_reference(self):
        import numpy as np
        import yaml
        cfg, path = self.stand_path()
        k1 = yaml.safe_load((ROOT / "envs/K1_Stand_Up.yaml").read_text())
        self.assertEqual(cfg["rewards"]["scales"], k1["rewards"]["scales"])
        self.assertEqual(cfg["control"]["joint_armature"], .004)
        self.assertEqual(path.shape, (2, 7, 33, 27))
        joints = ET.parse(SOURCE).findall("joint[@type='revolute']")
        for j, joint in enumerate(joints):
            angle = path[..., j]
            limit = joint.find("limit")
            self.assertGreaterEqual(float(angle.min()), float(limit.get("lower")) - 1e-6)
            self.assertLessEqual(float(angle.max()), float(limit.get("upper")) + 1e-6)
        self.assertTrue((path[..., 12:14] == 0).all())
        for d, direction in enumerate(("front", "back")):
            key = "ref_pose_" + direction
            ref = cfg["commands"][key]
            for field, values in k1["commands"][key].items():
                if field not in ("poses", "min_height"):
                    self.assertEqual(ref[field], values)
            np.testing.assert_allclose(path[d, :-1, -1, :25], path[d, 1:, 0, :25], atol=1e-6)
            velocity = np.diff(path[d, :, :, :22], axis=1) * 32 * 2 / np.array(ref["time"])[:, None, None]
            self.assertLess(np.max(np.abs(velocity)), 32.)
            defaults = cfg["init_state"]["default_joint_angles"]
            final = [next((v for k, v in defaults.items() if k in j.get("name")), defaults["default"]) for j in joints]
            np.testing.assert_allclose(path[d, -1, -1, :22], final)
        np.testing.assert_array_equal(path[0, :, -1, 25], [0, 1, 1, 1, 0, 0, 0])
        np.testing.assert_array_equal(path[1, :, -1, 25], [0, 0, 1, 0, 1, 0, 0])
        np.testing.assert_array_equal(path[1, :, -1, 26], [0, 0, 0, 1, 0, 0, 0])

    def test_getup_contact(self):
        try:
            from resources.Q1.retarget import Q1, Robot, contact_error
        except ImportError:
            self.skipTest("MuJoCo and SciPy are optional for checking the reference")
        _, path = self.stand_path()
        robot = Robot(Q1)
        for d, direction in enumerate(path):
            for i, segment in enumerate(direction):
                for pose in segment:
                    heights = robot.heights(pose[:22], pose[23])
                    goals = [key for key, flag in zip(("hand", "elbow"), pose[25:]) if flag]
                    if (d, i) in ((0, 2), (0, 3), (1, 3), (1, 4)):
                        self.assertTrue(goals)
                    self.assertLess(max(contact_error(heights, goals)), .002)
                    self.assertLess(abs(min(heights.values()) + pose[24]), .002)
