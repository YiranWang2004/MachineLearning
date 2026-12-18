"""Single-frame G1 walk pretraining and the matching kick environment."""

import torch

from .t1 import T1
from .t1_ball import T1_Ball


class _G1Asset:
    def _get_robot_asset(self, file):
        asset = super()._get_robot_asset(file)
        # The inherited rewards, offsets and motor limits assume waist, left leg, right leg.
        joints = self.gym.get_asset_dof_names(asset)
        expected = ["waist_yaw_joint"] + [
            f"{side}_{joint}_joint"
            for side in ("left", "right")
            for joint in ("hip_pitch", "hip_roll", "hip_yaw", "knee", "ankle_pitch", "ankle_roll")
        ]
        if list(joints) != expected:
            raise ValueError(f"Unexpected G1 DOF order in {file}: {joints}")
        return asset


class G1(_G1Asset, T1):
    """Use T1 velocity tracking with the single-frame T1_Ball actor layout."""

    def _assemble_actor_observations(self, commands_scale, noise_gravity, noise_ang_vel, noise_dof_pos, noise_dof_vel):
        norm = self.cfg["normalization"]
        phase = 2 * torch.pi * self.gait_process
        moving = (self.actions_gait > 1.0e-8).unsqueeze(-1)
        # Commands occupy the future relative ball x/y and kick direction slots.
        # Reserve the final 11 inputs for kick flags, velocity, direction, range and last ball xy.
        self.obs[:] = torch.cat(
            (
                noise_gravity * norm["gravity"],
                noise_ang_vel * norm["ang_vel"],
                self.commands * commands_scale,
                torch.stack((torch.cos(phase), torch.sin(phase)), dim=-1) * moving,
                noise_dof_pos * norm["dof_pos"],
                noise_dof_vel * norm["dof_vel"],
                self.actions,
                self.zero_obs[:, None].expand(-1, 11),
            ),
            dim=-1,
        )


class G1_Ball(_G1Asset, T1_Ball):
    """Use the original walk-to-ball, kick, reset and reward logic."""
