"""SingleFrameWalk command tracking, using the original G1 coefficients."""

from typing import NamedTuple

import torch

from .kinematics import angle_xy, wrap


class WalkHistory(NamedTuple):
    phase: torch.Tensor
    filtered: torch.Tensor
    angular: torch.Tensor
    ground: torch.Tensor
    raw: torch.Tensor


def tracking(cfg, commands, moving, local, filtered, angular):
    speed = commands.norm(dim=-1)
    ratio = commands[:, :2].abs().amax(-1).clamp(max=1)
    angle = wrap(angle_xy(local) - angle_xy(commands))
    direction = ratio * torch.exp(-angle.square() / 0.5) + (1 - ratio)
    terms = {}
    axes = ("x", "y", "yaw")
    names = ("tracking_lin_vel_x", "tracking_lin_vel_y", "tracking_ang_vel")
    for i, axis in enumerate(axes):
        lo, hi = cfg["tracking_sigma_speed"]
        a, b, c = cfg["tracking_yaw_sigma" if i == 2 else "tracking_sigma"]
        magnitude = commands[:, i].abs()
        sigma = torch.where(speed < lo, a + speed / lo * (b - a),
                            b + ((magnitude - lo) / (hi - lo)).clamp(0, 1) * (c - b))
        sigma = torch.where(moving.bool(), sigma, cfg["tracking_sigma_stand"])
        lo, hi = cfg["tracking_reward_" + axis + "_speed"]
        a, b, c = cfg["tracking_reward_" + axis + "_factor"]
        scale = torch.where(speed < lo, a + (b - a) * speed / lo,
                            b + (c - b) * ((speed - lo) / (hi - lo)).square().clamp(0, 1))
        shift = 0.1 + 0.2 * (magnitude if i == 0 else magnitude - 1).clamp(0, 1)
        alignment = (direction - shift) / (1 - shift)
        measured = angular[:, i] if i == 2 else filtered[:, i]
        reward = (torch.exp(-(commands[:, i] - measured).square() / sigma) - shift) / (1 - shift)
        factor = torch.where(reward < 0, scale.clamp(min=1) + 1 - alignment, scale * alignment)
        terms[names[i]] = reward * torch.where(moving.bool(), factor,
                                               scale * cfg["tracking_stand_factor"][i])
    return terms


def walk_history(r, batch, state, raw, phase, local, old, height):
    commands, moving = batch["commands"], batch["moving"]
    ratio = (commands.norm(dim=-1, keepdim=True) / r.norm["filter_weight_speed_range"]).clamp(0, 1)
    weight = ratio * r.norm["filter_weight"] + (1 - ratio) * r.norm["filter_weight_low_speed"]
    filtered = torch.lerp(old.filtered, local, weight)
    angular = torch.lerp(old.angular, state.vel[:, 3:6], weight)
    ground = torch.lerp(old.ground, state.pos[:, 2] - height, 0.2)
    h = WalkHistory(phase, filtered, angular, ground, raw)
    terms = tracking(r.r, commands, moving, local, filtered, angular)
    terms["hip_roll"] = (1 - moving) * state.joints[:, [2, 8]].abs().sum(-1)
    return terms, h
