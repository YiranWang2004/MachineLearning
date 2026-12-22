"""Measure K1 hand and foot support on a flat floor with the bundled get-up policy."""
from pathlib import Path
import sys

from isaacgym import gymtorch
from isaacgym.torch_utils import quat_from_euler_xyz, quat_rotate_inverse
import numpy as np
import torch
import yaml
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from envs import K1_Stand_Up


class Replay(K1_Stand_Up):
    def _reset_to_key_frame(self, ids):
        direction = (ids >= self.num_envs // 2).long()
        self.current_stand_up_info[ids, 0] = direction.int()
        self.start_joint_poses[ids, :-1] = self.get_up_poses[direction, 0, :-2]
        self.start_joint_poses[ids, -1] = self.torso_height[direction, 0]

    def _reset_root_states(self, ids):
        root = self.base_init_state.repeat(len(ids), 1)
        root[:, :2] = self.env_origins[ids, :2]
        pitch = self.start_joint_poses[ids, -2]
        root[:, 2] = torch.where(pitch > 0, 0.13, 0.08)
        root[:, 3:7] = quat_from_euler_xyz(torch.zeros_like(pitch), pitch, torch.zeros_like(pitch))
        self.root_states[ids] = root
        self.gym.set_actor_root_state_tensor(self.sim, gymtorch.unwrap_tensor(self.root_states))
        self.projected_gravity[ids] = quat_rotate_inverse(root[:, 3:7], self.gravity_vec[ids])

    def _check_termination(self):
        # Record one complete attempt per robot, including any falls.
        self.reset_buf.zero_()

    def _compute_reward(self):
        pass


def run():
    np.random.seed(42)
    torch.manual_seed(42)
    cfg = yaml.safe_load((ROOT / "envs/K1_Stand_Up.yaml").read_text())
    cfg["basic"]["headless"] = True
    cfg["env"].update(num_envs=512, env_spacing=2.)
    cfg["terrain"]["type"] = "plane"
    cfg["commands"]["gait_frequency"] = [1.5, 1.5]  # getUpEngine_k1.cfg
    cfg["randomization"].update(kick_interval_s=100., push_interval_s=100.)
    env = Replay(cfg)
    policy = torch.jit.load(str(ROOT / "pre-trained/GetUp/K1_stand_up.pt"), map_location=env.device).eval()
    names = env.gym.get_actor_rigid_body_names(env.envs[0], 0)
    indices = [names.index(side + "_" + part + "_link") for part in ("hand", "foot") for side in ("left", "right")]
    indices += [names.index(side + "_Arm_3") for side in ("Left", "Right")]
    obs, _ = env.reset()
    samples = []
    with torch.no_grad():
        for _ in range(250):
            obs, _, _, _ = env.step(policy(obs))
            samples.append(torch.cat((env.base_pos[:, 2:3], -env.projected_gravity[:, 2:3],
                                      env.contact_forces[:, indices, 2],
                                      env.body_states[:, indices, :7].flatten(1)), dim=1))
    return torch.stack(samples).cpu().numpy(), cfg


def lowest_z(body, index):
    """Filter out self-contact using each link's world-space collision surface."""
    names = ["Left_Arm_4", "Right_Arm_4", "Left_Foot", "Right_Foot", "Left_Arm_3", "Right_Arm_3"]
    path = ROOT / "resources/K1/meshes" / (names[index] + ".STL")
    triangles = np.fromfile(path, offset=84, dtype=[("normal", "3f4"), ("xyz", "(3,3)f4"), ("attribute", "u2")])
    vertices = triangles["xyz"].reshape(-1, 3)
    vertices = vertices[ConvexHull(vertices).vertices]
    rot = Rotation.from_quat(body[:, :, 3:].reshape(-1, 4))
    up = rot.as_matrix()[:, 2].reshape(*body.shape[:2], 3).astype(np.float32)
    z = body[:, :, 2] + np.vstack([(batch @ vertices.T).min(-1) for batch in np.array_split(up, 50)])
    if index in (2, 3):
        # Even actors have the box feet from simple_2. Odd actors use the STL.
        normal = up[:, ::2]
        z[:, ::2] = body[:, ::2, 2] + normal @ [.026, 0., -.022] - abs(normal) @ [.09, .035, .016]
    return z


def report(samples, cfg):
    dt = cfg["control"]["decimation"] * cfg["sim"]["dt"]
    speed = cfg["commands"]["gait_frequency"][0]
    heights = np.stack([lowest_z(samples[:, :, 8+i*7:15+i*7], i) for i in range(6)], axis=-1)
    for direction, data, z in zip(("front", "back"), np.split(samples, 2, axis=1), np.split(heights, 2, axis=1)):
        final = data[-round(.5 / dt):]
        success = (final[:, :, 0].min(0) > .43) & (final[:, :, 1].min(0) > .9)
        print(direction, "stable", success.sum(), "/", len(success))
        if not success.any():
            continue
        contacts = (z[:, success] < .01) & (data[:, success, 2:8] > 5.)
        times = np.cumsum(cfg["commands"]["ref_pose_" + direction]["time"]) / speed
        print("frame  seconds  hand L/R   foot L/R   Arm_3 L/R  (% samples with support)")
        for frame, time in enumerate(times, 1):
            index = round(time / dt) - 1
            rates = contacts[index-2:index+3].mean((0, 1))
            print(f"{frame:3d}    {time:5.2f}  ", " ".join(f"{rate:5.1%}" for rate in rates))
        for i, name in enumerate(["hand L", "hand R", "foot L", "foot R", "Arm_3 L", "Arm_3 R"]):
            majority = contacts[:, :, i].mean(1) > .5
            edges = np.flatnonzero(np.diff(np.r_[False, majority, False])) + 1
            print(name, "majority intervals (s)", np.round(edges.reshape(-1, 2) * dt, 2).tolist())


if __name__ == "__main__":
    report(*run())
