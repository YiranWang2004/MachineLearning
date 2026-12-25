"""G1+ locomotion with T1 observations, rewards and command sampling."""

from .t1 import SingleFrameWalk, T1
from .t1_ball import T1_Ball


class _G1Asset:
    def _get_robot_asset(self, file):
        asset = super()._get_robot_asset(file)
        # The inherited rewards, offsets and motor limits assume waist, left leg, right leg.
        joints = self.gym.get_asset_dof_names(asset)
        expected = ["base_waist_yaw_joint"] + [
            f"{side}_{joint}_joint"
            for side in ("left", "right")
            for joint in ("hip_pitch", "hip_roll", "hip_yaw", "knee", "ankle_pitch", "ankle_roll")
        ]
        if list(joints) != expected:
            raise ValueError(f"Unexpected G1+ DOF order in {file}: {joints}")
        bodies = self.gym.get_asset_rigid_body_names(asset)
        if bodies[0] != "pelvis":
            raise ValueError(f"G1+ requires a pelvis root for IMU observations in {file}")
        # Match g1_pl.xml. Use distinct bits for each hip and reserve bit 0 for
        # the ball. An actor collision filter of -1 preserves these shape masks.
        ranges = self.gym.get_asset_rigid_body_shape_indices(asset)
        shapes = self.gym.get_asset_rigid_shape_properties(asset)
        for body, mask in (("pelvis", 6), ("left_hip_roll_link", 2), ("right_hip_roll_link", 4)):
            span = ranges[bodies.index(body)]
            for i in range(span.start, span.start + span.count):
                shapes[i].filter = mask
        self.gym.set_asset_rigid_shape_properties(asset, shapes)
        return asset


class G1(_G1Asset, SingleFrameWalk):
    """Walk warm start for G1_Ball."""


class G1_History_Walk_V2(_G1Asset, T1):
    """Independent ten-frame walk policy using the T1 history runner."""


class G1_Ball(_G1Asset, T1_Ball):
    """Use the original walk-to-ball, kick, reset and reward logic."""
