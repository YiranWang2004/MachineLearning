"""Qyro Q1 V3 walking, kicking and stand-up tasks."""

from isaacgym import gymtorch
from isaacgym.torch_utils import quat_from_euler_xyz, quat_rotate_inverse
import torch

from utils.q1_support import load_support_path
from utils.utils import apply_randomization
from .t1_stand_up import T1_Stand_Up
from .t1 import T1, SingleFrameWalk
from .t1_ball import T1_Ball


LEGS = [
    f"{side}_{part}_joint"
    for side in ("left", "right")
    for part in ("hip_pitch", "hip_roll", "hip_yaw", "knee", "ankle_pitch", "ankle_roll")
]


class _Q1Asset:
    # Order seen from the torso. The unreduced stand-up asset is rooted at the pelvis.
    joint_order = ["waist_yaw_joint", "waist_roll_joint"] + LEGS

    def _get_robot_asset(self, file):
        asset = super()._get_robot_asset(file)
        names = list(self.gym.get_asset_dof_names(asset))
        if names != self.joint_order:
            raise ValueError(f"Unexpected Q1 DOF order in {file}: {names}")
        return asset


class Q1(_Q1Asset, T1):
    """Ten-frame walk with mirrored observations and actions."""


class Q1_WalkForKick(_Q1Asset, SingleFrameWalk):
    """Single-frame velocity tracking with the same interface as Q1_Ball."""


class Q1_Ball(_Q1Asset, T1_Ball):
    """Walk to the ball and kick in the requested direction."""


class Q1_Stand_Up(_Q1Asset, T1_Stand_Up):
    """One front/back policy on the original pelvis-rooted Q1."""

    joint_order = LEGS + ["waist_roll_joint", "waist_yaw_joint"] + [
        f"{side}_{joint}_joint"
        for side in ("left", "right")
        for joint in ("shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow")
    ]
    head = slice(0, 0)  # Fixed on Q1.
    arms = slice(14, 22)
    leg_group = slice(0, 12)
    leg_start = 0

    def _init_buffers(self):
        super()._init_buffers()
        self.reference = torch.as_tensor(load_support_path(self.cfg["commands"]), device=self.device)
        names = self.gym.get_actor_rigid_body_names(self.envs[0], self.actor_handles[0])
        self.support_ids = [names.index(f"{side}_{part}_link")
                            for part in ("ankle_roll", "wrist_yaw", "shoulder_yaw", "elbow")
                            for side in ("left", "right")]
        # Conservative maximum distances from each link origin to its contact surface.
        self.near_ground = torch.tensor([.125, .095, .12, .15], device=self.device).repeat_interleave(2)
        self.support_counts = torch.zeros(2, 2, 6, device=self.device)

    def _get_current_ref_pos(self):
        direction, frame, initial = self.current_stand_up_info.unbind(-1)
        ratio = self.current_stand_up_timer / self.get_up_poses[direction, frame, -1]
        # Hold a randomly sampled starting frame until its first timer expires.
        u = torch.where(frame == initial, 1., ratio.clamp(0., 1.)) * (self.reference.size(2) - 1)
        i = u.long().clamp_max(self.reference.size(2) - 2)
        target = torch.lerp(self.reference[direction, frame, i], self.reference[direction, frame, i + 1],
                            (u - i).unsqueeze(-1))
        self.support_mask = target[:, 25:] >= .5
        return target[:, :25]

    def _compute_reward(self):
        super()._compute_reward()
        # Separate diagnostics, never added to the K1 reward or actor observations.
        pos = self.body_states[:, self.support_ids, :3]
        height = pos[:, :, 2] - self.terrain.terrain_heights(pos.reshape(-1, 3)).view(self.num_envs, -1)
        contact = (height < self.near_ground) & (self.contact_forces[:, self.support_ids, 2] > 5.)
        actual = torch.cat((contact[:, :4], contact[:, 4:6] | contact[:, 6:]), dim=1)
        expected = torch.cat((torch.ones_like(self.support_mask), self.support_mask.repeat_interleave(2, dim=1)), dim=1)
        direction = self.current_stand_up_info[:, 0]
        for d in (0, 1):
            active = expected & (direction == d).unsqueeze(-1)
            self.support_counts[d, 0] += (active & actual).sum(0)
            self.support_counts[d, 1] += active.sum(0)

    def collect_statistics(self):
        counts = self.support_counts.cpu().numpy()
        self.support_counts.zero_()
        result = {}
        for d, direction in enumerate(("front", "back")):
            for i, limb in enumerate(("left_foot", "right_foot", "left_hand", "right_hand", "left_elbow", "right_elbow")):
                if counts[d, 1, i] > 0:
                    result[f"contact/{direction}/{limb}"] = counts[d, 0, i] / counts[d, 1, i]
        return result

    def _reset_root_states(self, env_ids):
        # Use the collision surface of each reference, not the lowest link origin.
        # An indexed reset avoids taking an extra physics step for the other robots.
        direction, frame = self.current_stand_up_info[env_ids, :2].unbind(-1)
        root = self.base_init_state.repeat(len(env_ids), 1)
        root[:, :2] = apply_randomization(self.env_origins[env_ids, :2],
                                         self.cfg["randomization"].get("init_base_pos_xy"))
        root[:, 2] = self.terrain.terrain_heights(root[:, :2]) + self.torso_height[direction, frame] + self.spawn_height_offset
        roll, pitch = apply_randomization(self.start_joint_poses[env_ids, -3:-1],
                                          self.cfg["noise"].get("initial_torso")).unbind(-1)
        yaw = torch.rand(len(env_ids), device=self.device) * (2 * torch.pi)
        root[:, 3:7] = quat_from_euler_xyz(roll, pitch, yaw)
        self.root_states[env_ids] = root
        indices = env_ids.to(torch.int32)
        self.gym.set_actor_root_state_tensor_indexed(
            self.sim, gymtorch.unwrap_tensor(self.root_states), gymtorch.unwrap_tensor(indices), len(indices)
        )
        self.projected_gravity[env_ids] = quat_rotate_inverse(root[:, 3:7], self.gravity_vec[env_ids])
        self.base_ang_vel[env_ids] = 0.
        self.base_lin_vel[env_ids] = 0.
        self.actions[env_ids] = (self.dof_pos[env_ids] - self.default_dof_pos) / self.cfg["control"]["action_scale"]
        self.last_actions[env_ids] = self.actions[env_ids]
        self.gait_process[env_ids] = self.execution_time[env_ids] / self.get_up_poses[direction, -1, -2]

    def _reward_actions_in_range(self):
        # All 22 outputs control joints, including the right elbow.
        return (self.actions_raw.abs() - self.cfg["normalization"]["clip_actions"]).clamp_min(0).sum(-1)
