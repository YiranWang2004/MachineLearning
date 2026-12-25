"""Single-frame PhysX collection. Keep simulator rewards and model boundaries distinct."""

import math

import torch

from .model import State
from .observations import reward_context


def context(env):
    # Gains and encoder offsets are resampled on reset. Store values, not env IDs.
    return torch.cat((
        env.dof_stiffness / env.default_dof_stiffness.clamp_min(1e-6) - 1,
        env.dof_damping / env.default_dof_damping.clamp_min(1e-6) - 1,
        env.dof_pos_offset,
        env.base_mass_scaled,
        # motor_input uses this last channel for the old PD target's time share.
        env.delay_steps[:, None].float() / env.cfg["control"]["decimation"],
    ), -1)


def discontinuity(env, before, done, changed):
    mask = done.clone()
    if env.common_step_counter % math.ceil(env.cfg["randomization"]["kick_interval_s"] / env.dt) == 0:
        mask.fill_(True)
    if env.terrain.type != "plane":
        # T1 wraps the robot across terrain borders after computing the reward.
        delta = (env.root_states[:, :2] - before["state"][:, :2]).abs()
        mask |= (delta[:, 0] > env.terrain.env_width / 2) | (delta[:, 1] > env.terrain.env_length / 2)
    if changed is not None:
        mask |= env.reset_ball | (env.changed_ball_vel != changed)
        mask |= (env.ball_end_target != before["target"]).any(-1) | (env.request_changed == 0)
    return mask


class Collector:
    def __init__(self, env, model, replay):
        self.env, self.model, self.replay = env, model, replay
        self.kick = env.cfg["basic"]["task"] == "G1_Ball"
        self.obs, info = env.reset()
        self.priv = info["privileged_obs"]

    @torch.no_grad()
    def collect(self, steps):
        env = self.env
        for _ in range(steps):
            # Walk mutates obs and privileged_obs in place. Take both snapshots first.
            mean = self.model.actor(self.obs)
            action = mean + self.model.logstd.exp() * torch.randn_like(mean)
            before = dict(state=State.read(env), obs=self.obs.clone(), priv=self.priv.clone(),
                          action=action, mean=mean, offset=env.dof_pos_offset.clone(),
                          last_target=env.last_dof_targets.clone(),
                          context=context(env), **reward_context(env))
            if self.kick:
                before.update(ball_buffer=env.buffered_global_ball_pos.clone(),
                              ball_index=env.delay_ball_pos.clone(),
                              frozen=env.ball_freeze_at_kick.clone(),
                              frozen_ball=env.ball_pos_at_kick.clone())
            changed = env.changed_ball_vel.clone() if self.kick else None
            self.obs, reward, done, info = env.step(action)
            self.priv = info["privileged_obs"]
            boundary = discontinuity(env, before, done, changed)
            contact = (env.ball_kicked_counter == 1) if self.kick else torch.zeros_like(done)
            self.replay.add(reward=reward, done=done, contact=contact, boundary=boundary, **before)
