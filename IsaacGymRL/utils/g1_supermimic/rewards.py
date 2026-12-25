"""G1 and G1_Ball terms for imagination. PhysX rewards pass through unchanged."""

from typing import NamedTuple

import torch
from torch.nn import functional as F

from .kinematics import angle_xy, inverse_rotate, local_xy, rotate, wrap, yaw
from .walk import WalkHistory, walk_history


REAL_ONLY = frozenset({
    "torques", "torque_tiredness", "power", "torque_limits", "collision",
    "feet_slip", "feet_swing", "ground_pressure", "ball_walk_target_overshoot",
})


def squared(x):
    return x.square().sum(-1)


def world_root_vel(state):
    return torch.cat((state.vel[..., :3], rotate(state.quat, state.vel[..., 3:6])), -1)


class History(NamedTuple):
    phase: torch.Tensor
    filtered: torch.Tensor
    pose: torch.Tensor
    close: torch.Tensor
    hit: torch.Tensor
    ages: torch.Tensor
    peak: torch.Tensor
    before: torch.Tensor
    sole: torch.Tensor
    request: torch.Tensor


class Rewards:
    def __init__(self, cfg, default, limits, dt):
        self.cfg, self.dt, self.default = cfg, dt, default
        self.r = cfg["rewards"]
        self.b = self.r.get("ball_parameters")
        self.norm = cfg["normalization"]
        self.clip = self.norm["clip_actions"]
        self.freq = self.norm["action_frequence_limit"]
        self.weights = {k: v * dt for k, v in self.r["scales"].items() if v and k not in REAL_ONLY}
        self.lower, self.upper = limits.unbind(-1)
        self.margin = (self.upper - self.lower) * 0.5 * (1 - self.r["soft_dof_pos_limit"])
        self.sole_offset = limits.new_tensor(cfg["asset"]["feet_sole_pos"])
        self.sides = limits.new_tensor([1., -1.])
        self.centers = limits.new_tensor([0.25, 0.75])
        if self.b:
            self.edges = limits.new_tensor(cfg["asset"]["feet_edge_pos"])
            self.age = torch.arange(self.b["ball_kicked_clipped_counter"] + 1, device=limits.device)
            self.decay = 1 - self.age / self.b["ball_kicked_max_counter"]

    def start(self, batch):
        if not self.b:
            return WalkHistory(batch["phase"], batch["filtered"], batch["angular"],
                               batch["ground"], batch["last_raw"])
        count = batch["counter"]
        ages = (count[:, None] == self.age + 1).float()
        return History(batch["phase"], batch["filtered"], batch["priv"][:, 14],
                       batch["priv"][:, 15], (count > 0).float(), ages, batch["peak"],
                       batch["before"], batch["sole"], batch["request"])

    def command(self, state, target):
        delta = target - state.ball[:, :2]
        distance = delta.norm(dim=-1).clamp(1e-6, self.cfg["ball"]["kick_strong"]["range"])
        return angle_xy(delta), (2 * self.b["ball_friction"] * distance).sqrt()

    def pose_ratio(self, ball, heading, old):
        b = self.b
        rel = local_xy(ball, heading)
        scale, width = b["ball_y_dis_ratio"]
        lateral = (rel[:, 1].abs() - scale * b["kick_pose_y_off"]) / (width * self.cfg["asset"]["ball"]["radius"])
        rotation = (heading.abs() - b["ball_rotation_offset"]) / 0.4
        distance = (ball.norm(dim=-1) - b["ball_distance_offset"]) / 0.4
        bearing = (angle_xy(rel).abs() - 0.3) / 1.2
        ratio = torch.stack((lateral, rotation, distance, bearing), -1).amax(-1).clamp(0, 1)
        return old + (2 * ratio - 1 - old).clamp(-2 * self.dt, 2 * self.dt)

    def kick(self, state, h, prob, flags, target, edges, foot_yaw, height, ball, filtered):
        b = self.b
        strong, inaccurate, allow = flags.unbind(-1)
        direction, expected = self.command(state, target)
        heading = wrap(direction - yaw(state.quat))
        close = self.pose_ratio(ball, heading, h.close)
        first = (1 - h.hit) * prob
        hit = h.hit + first
        ages = torch.cat((first[:, None], h.ages[:, :-1]), -1)
        # Carry the probability of each first-touch time through the reward window.
        window = (ages * self.decay).sum(-1)
        pose = (h.pose + (1 - hit) * b["kick_pose_increase_value"]).clamp(max=1)
        pose = pose * (h.hit + (1 - h.hit) * ((1 - close) / (2 * self.dt)).clamp(0, 1))
        pose_scale = torch.lerp(pose.square(), torch.ones_like(pose), allow)
        dist = (edges[..., :2] - state.ball[:, None, None, :2]).norm(dim=-1).amin(-1)
        foot_weight = F.softmax(-dist / self.cfg["asset"]["ball"]["radius"], dim=-1)
        error = wrap(foot_yaw - direction[:, None] - self.sides * b["target_sole_yaw_angle"])
        sole = (foot_weight * torch.exp(-error.square() / b["target_sole_yaw_sigma"])).sum(-1)
        sole = torch.lerp(sole, torch.minimum(sole, h.sole), h.hit)
        vel = state.speed[:, :2]
        speed = vel.norm(dim=-1)
        peak = torch.lerp(speed, torch.maximum(speed, h.peak), h.hit)
        before = torch.lerp(speed, h.before, hit)
        request = h.request + 1
        sigma = torch.where(inaccurate > 0.5, b["kick_direction_sigma_just_hit"],
                            float(b["kick_direction_sigma_range"]))
        error = wrap(angle_xy(vel) - direction)
        score = 2 * torch.exp(-error.square() / sigma) - 1
        lo, hi = b["base_height_scaling"]
        positive = ((height - lo) / (hi - lo)).clamp(0, 1) * pose_scale
        if not b["disable_sole_yaw_direction_penalty"]:
            positive = positive * (1 - 0.5 * (1 - allow) * (1 - sole))
        negative = b["kick_direction_negative_factor"] * (1 - 0.45 * before.clamp(max=2))
        negative = negative * (0.1 + 0.9 * ((request * self.dt - 0.25) / 0.5).clamp(0, 1))
        # Suppress undefined headings at rest. The velocity term starts one step later.
        quality = score * torch.where(score < 0, negative, positive) * speed.clamp(max=1e-3) * 1000
        direction_reward = quality * window
        match = torch.exp(-(expected - peak).square() / b["ball_velocity_range_sigma_scale"])
        velocity = torch.where(quality < 0, 0.1 * peak * direction_reward,
                               match * quality * (window - first))
        forward = local_xy(vel, direction)[:, 0]
        power = strong * direction_reward * torch.where(quality < 0, 0.1 * peak, forward.clamp(min=0))

        x0, x1 = b["kick_pose_x"]
        offset = x0 + (x1 - x0) * close.clamp(min=0)
        goal = ball + offset[:, None] * torch.stack((heading.cos(), heading.sin()), -1)
        approach = (filtered[:, :2] * F.normalize(goal, dim=-1, eps=1e-3)).sum(-1)
        approach = torch.where(approach < 0, approach * b["negative_walk_speed_factor"],
                               torch.minimum(approach, b["clip_max_speed_near_ball"] + close.clamp(min=0)))
        terms = dict(ball_kick_direction=direction_reward, ball_kick_velocity=velocity,
                     ball_kick_velocity_strong=power, ball_walk_speed=(1 - hit) * approach,
                     ball_sole_yaw=pose_scale * sole * window * (quality > 0).float())
        return terms, (pose, close, hit, ages, peak, before, sole, request)

    def clip_action(self, raw):
        action = raw.clamp(-self.clip, self.clip)
        if self.b:
            return action
        return torch.cat((action[..., :-1], raw[..., -1:].clamp(*self.freq)), -1)

    def step(self, prev, state, history, raw, last, prob, batch, height, measured_ball=None):
        r = self.r
        actions = self.clip_action(raw)
        # T1_Ball uses the preceding action for gait while SingleFrameWalk uses the current one.
        gait = last if self.b else actions
        freq = (gait[:, -1].clamp(*self.freq) + r["target_frequence"]) * batch["moving"]
        phase = (history.phase + self.dt * freq) % 1
        local_vel = inverse_rotate(state.quat, state.vel[:, :3])
        feet, rotations = state.feet()
        base_yaw, foot_yaw = yaw(state.quat), yaw(rotations)
        if self.b:
            filtered = torch.lerp(history.filtered, local_vel, self.norm["filter_weight"])
            origin = (feet + rotate(rotations, self.sole_offset.expand_as(feet))).mean(1)
            edges = feet[:, :, None] + rotate(rotations[:, :, None], self.edges[None, None])
            ball = local_xy((state.ball if measured_ball is None else measured_ball) - origin, base_yaw)
            terms, memory = self.kick(state, history, prob, batch["obs"][:, 51:54], batch["target"],
                                      edges, foot_yaw, height, ball, filtered)
            h = History(phase, filtered, *memory)
        else:
            ball = None
            terms, h = walk_history(self, batch, state, raw, phase, local_vel, history, height)
        x, y, z, w = rotations.unbind(-1)
        roll = torch.atan2(2 * (w * x + y * z), 1 - 2 * (x.square() + y.square()))
        diff = wrap(foot_yaw[:, 1] - foot_yaw[:, 0])
        lateral = local_xy(feet[:, 1] - feet[:, 0], base_yaw)[:, 1]
        swing = 0.5 * r["swing_period"] - (phase[:, None] - self.centers).abs()
        swing = torch.sigmoid(swing / self.dt) * batch["moving"][:, None]
        dz = (feet[:, 0, 2] - feet[:, 1, 2])[:, None] * self.sides
        low = (dz - r["feet_height_ref"]).clamp(max=0)
        root = world_root_vel(state)
        alive = (torch.sigmoid((height - r["terminate_height"]) / 0.02)
                 * torch.sigmoid((1 - squared(root) / r["terminate_vel"]) * 20))
        target = self.default + (actions if self.b else raw)[:, :-1]
        terms.update(
            terminate=1 - alive, base_height=(height - r["base_height_target"]).square(),
            orientation=squared(state.gravity()[:, :2]) * (1 + h.hit if self.b else 1),
            lin_vel_z=h.filtered[:, 2].square(), ang_vel_xy=squared(state.vel[:, 3:5]),
            root_acc=squared((root - world_root_vel(prev)) / self.dt),
            dof_vel=squared(state.vel[:, 6:]),
            dof_acc=squared((state.vel[:, 6:] - prev.vel[:, 6:]) / self.dt),
            action_rate=squared(actions - last),
            dof_pos_limits=(state.joints - state.joints.clamp(self.lower + self.margin,
                                                             self.upper - self.margin)).abs().sum(-1),
            actions_in_range=(raw[:, :-1] - actions[:, :-1]).abs().sum(-1),
            action_pos_limits=(target - target.clamp(self.lower, self.upper)).abs().sum(-1),
            waist=state.joints[:, 0].square() + raw[:, 0].square(),
            waist_action=(last[:, 0] - actions[:, 0]).abs(),
            feet_yaw_diff=diff.square(),
            feet_yaw_mean=wrap(base_yaw - foot_yaw[:, 0] - 0.5 * diff).square(),
            feet_roll=squared(roll), feet_distance=(r["feet_distance_ref"] - lateral.abs()).clamp(0, 0.1),
            gait_phase_factor=(actions[:, -1] - actions[:, -1].clamp(*self.freq)).square(),
            feet_height=(swing * (1 - torch.exp(-low.square() / 0.0005))).sum(-1),
        )
        if not self.b:
            speed = batch["commands"].norm(dim=-1)
            ratio = (speed / 0.1).clamp(max=1)
            wide = (lateral.abs() - 0.8 * r["feet_distance_ref"]).clamp(0, 0.1)
            terms.update(
                base_height=(state.pos[:, 2] - h.ground - r["base_height_target"]).square(),
                waist_action=(history.raw[:, 0] - raw[:, 0]).abs(),
                gait_phase_factor=(raw[:, -1] - actions[:, -1]).abs(),
                feet_height=terms["feet_height"] * (1 - (speed / 0.5).clamp(max=1)),
                feet_distance=ratio * terms["feet_distance"] + (1 - ratio) * 3 * wide,
            )
        weighted = {key: terms[key] * scale for key, scale in self.weights.items()}
        return weighted, alive, h, ball
