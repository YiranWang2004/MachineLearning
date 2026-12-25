"""The G1_Ball single-frame actor and privileged critic layout."""

import math

import torch

from .kinematics import inverse_rotate, local_xy, wrap, yaw


def reward_context(env):
    """Capture the B-Human state before step() updates the counters in place."""
    moving = torch.ones_like(env.gait_process)
    moving[env.still_envs] = 0
    if env.cfg["basic"]["task"] == "G1":
        return dict(moving=moving, phase=env.gait_process.clone(), filtered=env.filtered_lin_vel.clone(),
                    angular=env.filtered_ang_vel.clone(), ground=env.filtered_height.clone(),
                    commands=env.commands.clone(), last_raw=env.last_raw_actions.clone())
    return dict(
        moving=moving, phase=env.gait_process.clone(), filtered=env.filtered_lin_vel.clone(),
        counter=env.ball_kicked_counter.clone(), peak=env.ball_velocity_norm_at_kick.clone(),
        before=env.ball_vel_before_kick.clone(), sole=env.kick_sole_yaw_ratio.clone(),
        request=env.request_changed.clone(), target=env.ball_end_target.clone(),
        relative=env.ball_pos[:, :2].clone(),
    )


def observe(rewards, state, history, batch, action, height, ball, last_ball, joint_velocity):
    """Rebuild a noise-free frame using the supplied relative ball measurements."""
    norm = rewards.norm
    if rewards.b:
        heading = yaw(state.quat)
        direction, expected = rewards.command(state, batch["target"])
        angle = wrap(direction - heading)[:, None]
        command = torch.cat((ball * norm["ball_pos"], angle / math.pi), -1)
        extra = torch.cat((
            batch["obs"][:, 51:54], local_xy(state.speed, heading) * norm["ball_vel"],
            torch.zeros_like(angle), angle.sin(), angle.cos(), expected[:, None] * norm["ball_kick_range"],
            last_ball * norm["ball_pos"],
        ), -1)
        counters = torch.stack((history.pose, history.close), -1)
    else:
        command = torch.cat((batch["commands"][:, :2] * norm["lin_vel"],
                             batch["commands"][:, 2:] * norm["ang_vel"]), -1)
        extra = command.new_zeros((len(command), 11))
        counters = extra[:, :2]
    phase = (2 * math.pi * history.phase)[:, None]
    moving = batch["moving"][:, None]
    joints = state.joints - batch["offset"] - rewards.default
    obs = torch.cat((
        state.gravity() * norm["gravity"], state.vel[:, 3:6] * norm["ang_vel"],
        command, phase.cos() * moving, phase.sin() * moving,
        joints * norm["dof_pos"], joint_velocity * norm["dof_vel"],
        rewards.clip_action(action), extra,
    ), -1)
    priv = torch.cat((
        batch["priv"][:, :4], inverse_rotate(state.quat, state.vel[:, :3]) * norm["lin_vel"],
        height[:, None], batch["priv"][:, 8:14], counters,
    ), -1)
    return obs, priv
