"""Single-frame G1 walk pretraining and the matching kick environment."""

from .t1 import SingleFrameWalk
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


class G1(_G1Asset, SingleFrameWalk):
    """Walk warm start for G1_Ball."""


class G1_Ball(_G1Asset, T1_Ball):
    """Use the original walk-to-ball, kick, reset and reward logic."""
