"""G1+ joint robot/ball dynamics for short differentiable rollouts."""

from typing import NamedTuple

import torch
from torch import nn
from torch.nn import functional as F

from .kinematics import ankles, inverse_rotate, multiply, rotate


class State(NamedTuple):
    pos: torch.Tensor
    quat: torch.Tensor
    joints: torch.Tensor
    vel: torch.Tensor  # world linear, pelvis angular, 13 joint velocities
    ball: torch.Tensor
    speed: torch.Tensor

    @classmethod
    def read(cls, env):
        """Snapshot before env.step mutates the PhysX tensor views."""
        root, ball = env.root_states, env.ball_root_states
        angular = inverse_rotate(root[:, 3:7], root[:, 10:13])
        return torch.cat((root[:, :7], env.dof_pos, root[:, 7:10], angular,
                          env.dof_vel, ball[:, :3], ball[:, 7:10]), -1)

    @classmethod
    def unpack(cls, data):
        return cls(*data.split((3, 4, 13, 19, 3, 3), dim=-1))

    def gravity(self):
        x, y, z, w = self.quat.unbind(-1)
        return torch.stack((2 * (w * y - x * z), -2 * (y * z + w * x),
                            2 * (x.square() + y.square()) - 1), -1)

    def feet(self):
        return ankles(self.pos, self.quat, self.joints)


def joint_network(inputs, width):
    """Three shared layers. Outputs 19 robot and 3 ball velocity changes and a hit logit."""
    layers = []
    for size in (inputs, width, width):
        layers.extend((nn.Linear(size, width), nn.LayerNorm(width), nn.SiLU()))
    output = nn.Linear(width, 23)
    nn.init.constant_(output.bias[-1:], -4.0)
    nn.init.zeros_(output.weight[19:22])
    nn.init.zeros_(output.bias[19:22])
    return nn.Sequential(*layers, output)


def integrate_robot(state, dv, dt, substeps):
    vel = state.vel + torch.cat((rotate(state.quat, dv[..., :3]), dv[..., 3:]), -1)
    avg = torch.lerp(state.vel, vel, (substeps + 1) / (2 * substeps))
    pos = state.pos + dt * avg[..., :3]
    delta = torch.cat((avg[..., 3:6] * (0.5 * dt), torch.ones_like(avg[..., :1])), -1)
    quat = F.normalize(multiply(state.quat, delta), dim=-1)
    return pos, quat, state.joints + dt * avg[..., 6:], vel
