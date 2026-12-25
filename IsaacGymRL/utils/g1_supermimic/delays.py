"""Delay handling shared by supervised dynamics fitting and differentiable rollouts."""

import torch


def motor_input(control, raw, sample, previous):
    """Return the time-averaged PD command and the final setpoint for the next step.

    The last context channel is the fraction of substeps using the old target.
    Keep the MLP's motor input in action units. Gait is not a PD joint.
    Supports both [T, B, ...] replay windows and [B, ...] imagined steps.
    """
    scale = control.cfg["control"]["action_scale"]
    center = control.default + sample["offset"]
    action = control.clip_action(raw)
    target = (center + scale * action[..., :13]).clamp(control.lower, control.upper)
    effective = torch.lerp(target, previous, sample["context"][..., -1:])
    command = torch.cat(((effective - center) / scale, action[..., 13:]), -1)
    return command, target


def advance_ball(buffer, predicted, index):
    """Match T1_Ball's append-then-index order in world coordinates."""
    updated = torch.cat((buffer[:, 1:], predicted[:, None]), dim=1)
    position = updated.gather(1, index[:, None, None].expand(-1, 1, 3)).squeeze(1)
    return updated, position
