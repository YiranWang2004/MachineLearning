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
        root = env.root_states
        angular = inverse_rotate(root[:, 3:7], root[:, 10:13])
        fields = [root[:, :7], env.dof_pos, root[:, 7:10], angular, env.dof_vel]
        if hasattr(env, "ball_root_states"):
            ball = env.ball_root_states
            fields.extend((ball[:, :3], ball[:, 7:10]))
        return torch.cat(fields, -1)

    @classmethod
    def unpack(cls, data):
        size = 0 if data.shape[-1] == 39 else 3
        return cls(*data.split((3, 4, 13, 19, size, size), dim=-1))

    def gravity(self):
        x, y, z, w = self.quat.unbind(-1)
        return torch.stack((2 * (w * y - x * z), -2 * (y * z + w * x),
                            2 * (x.square() + y.square()) - 1), -1)

    def feet(self):
        return ankles(self.pos, self.quat, self.joints)


def joint_network(inputs, width, kick=True):
    """Three shared layers. Outputs 19 robot and 3 ball velocity changes and a hit logit."""
    layers = []
    for size in (inputs, width, width):
        layers.extend((nn.Linear(size, width), nn.LayerNorm(width), nn.SiLU()))
    output = nn.Linear(width, 23 if kick else 19)
    if kick:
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


class JointWorld(nn.Module):
    """Joint SuperMimic dynamics. The environment supplies the terrain and reach."""

    def __init__(self, cfg, default, width, reach, context_dim=0):
        super().__init__()
        self.substeps = cfg["control"]["decimation"]
        self.dt = cfg["sim"]["dt"] * self.substeps
        self.z_ref = cfg["rewards"]["base_height_target"]
        self.kick = cfg["basic"]["task"] == "G1_Ball"
        if self.kick:
            self.radius = cfg["asset"]["ball"]["radius"]
            self.reach = reach
        self.register_buffer("default", default.reshape(13).clone())
        self.register_buffer("scale", default.new_tensor([0.15] * 3 + [0.8] * 3 + [6.] * 13))
        self.register_buffer("gravity_step", default.new_tensor(cfg["sim"]["gravity"]) * self.dt)
        # z, gravity, body twist, joint state, action, relative ball state, both ankles
        self.joint = joint_network(50 + (12 if self.kick else 0) + context_dim, width, self.kick)

    @torch.no_grad()
    def import_walk(self, source, source_height):
        """Expand a walking MLP with twelve inputs and four outputs for the ball."""
        if not self.kick:
            raise ValueError("Only G1_Ball accepts walk dynamics")
        first, last = self.joint[0], self.joint[-1]
        weight = source["joint.0.weight"]
        if weight.shape != first.weight[:, :-12].shape:
            raise ValueError("Walking model width or context differs from the kick model")
        # Match the walking affine transform despite different height and joint centers.
        shift = weight.new_zeros(weight.shape[1])
        shift[0] = 10 * (self.z_ref - source_height)
        shift[10:23] = 3 * (self.default - source["default"])
        first.weight[:, :-12].copy_(weight)
        first.weight[:, -12:].zero_()
        first.bias.copy_(source["joint.0.bias"] + weight @ shift)
        for i in range(1, len(self.joint) - 1):
            self.joint[i].load_state_dict({
                k: source[f"joint.{i}.{k}"] for k in self.joint[i].state_dict()
            })
        key = "joint." + str(len(self.joint) - 1)
        last.weight[:19].copy_(source[key + ".weight"])
        last.bias[:19].copy_(source[key + ".bias"])

    def forward(self, state, action, terrain_heights, context=None):
        q = state.quat
        local = inverse_rotate(q, state.vel[:, :3])
        z = state.pos[:, 2] - terrain_heights(state.pos)
        inputs = [
            (z[:, None] - self.z_ref) * 10, state.gravity(), local, state.vel[:, 3:6] * 0.3,
            (state.joints - self.default) * 3, state.vel[:, 6:] * 0.1, action,
        ]
        if context is not None:
            inputs.append(context)
        if self.kick:
            rel = inverse_rotate(q, state.ball - state.pos)
            rel_v = inverse_rotate(q, state.speed) - local
            feet = state.feet()[0] - state.ball[:, None]
            inputs.extend((rel * 3, rel_v, inverse_rotate(q[:, None], feet).flatten(1) * 3))
        prediction = self.joint(torch.cat(inputs, -1))
        dv, hit = prediction[:, :19], prediction[:, 19:]
        robot = integrate_robot(state, dv * self.scale, self.dt, self.substeps)
        if not self.kick:
            return State(*robot, state.ball, state.speed), None
        logit = hit[:, 3] - 20 * F.relu(rel.norm(dim=-1) - self.reach)
        speed = state.speed + self.gravity_step + rotate(q, hit[:, :3])
        floor = self.radius + terrain_heights(state.ball)
        vz = torch.maximum(speed[:, 2], (floor - state.ball[:, 2]) / self.dt)
        speed = torch.cat((speed[:, :2] * 0.998, vz[:, None]), -1)
        return State(*robot, state.ball + self.dt * speed, speed), logit

    def loss(self, window, terrain_heights, context=None):
        """Autoregressive fit up to the first reset or external discontinuity."""
        states = window["state"]
        state = State.unpack(states[0])
        valid = torch.ones_like(window["boundary"][0], dtype=torch.bool)
        total = states.new_zeros(())
        count = states.new_zeros(())
        for i, action in enumerate(window["action"][:-1]):
            valid = valid & ~window["boundary"][i].bool()
            state, logits = self(state, action, terrain_heights,
                                 context[i] if context is not None else None)
            truth = State.unpack(states[i + 1])
            vel = ((state.vel - truth.vel) / self.scale).square().mean(-1)
            pose = ((state.joints - truth.joints) * 25).square().mean(-1)
            pose = pose + ((state.pos - truth.pos) * 50).square().mean(-1)
            error = vel + pose
            if self.kick:
                contact = window["contact"][i].float()
                hit = F.binary_cross_entropy_with_logits(logits, contact, reduction="none")
                ball = (state.speed - truth.speed).square().mean(-1)
                error = error + (1 + 20 * contact) * (ball + hit)
            total = total + torch.where(valid, error, 0.).sum()
            count = count + valid.sum()
        return total / count.clamp_min(1)
