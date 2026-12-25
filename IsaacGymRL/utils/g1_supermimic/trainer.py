"""SuperMimic on the original single-frame Isaac Gym environments."""

from copy import deepcopy

import torch

from utils.model import ActorCritic

from .checkpoints import initialize_kick, load_checkpoint, restore, snapshot
from .collector import Collector, context
from .delays import advance_ball, motor_input
from .model import JointWorld, State
from .observations import observe
from .policy import optimize, update_policy
from .replay import Replay, ema
from .rewards import Rewards


class Trainer:
    def __init__(self, env):
        self.env = env
        cfg = env.cfg
        self.basic, self.options = cfg["basic"], cfg["supermimic"]
        self.task = self.basic["task"]
        self.device = env.device
        self.terrain = env.terrain.terrain_heights
        self.reward = Rewards(cfg, env.default_dof_pos, env.dof_pos_limits, env.dt)
        self.model = ActorCritic(14, 62, 16).to(self.device)
        self.critic = deepcopy(self.model.critic)
        self.world = JointWorld(cfg, env.default_dof_pos, self.options["width"],
                                self.options["reach"], context(env).shape[-1]).to(self.device)
        checkpoint = None
        if self.basic["checkpoint"]:
            checkpoint = load_checkpoint(self.basic["checkpoint"], self.device)
            if self.basic["transfer"]:
                initialize_kick(self.basic["transfer"], checkpoint, self.model, self.world)
        self.slow = deepcopy(self.world).requires_grad_(False)
        self.optimizers = self.make_optimizers()
        self.iteration = 0
        if self.basic["resume"]:
            self.iteration = restore(checkpoint, self.task, self.model, self.world, self.slow,
                                     self.critic, self.optimizers)
            self.basic["start_iteration"] = self.iteration
            if self.basic["max_iterations"] <= self.iteration:
                raise ValueError("Resume needs --max_iterations above the checkpoint iteration")
        self.replay = Replay(self.options["replay_length"], env.num_envs, self.device)
        self.collector = Collector(env, self.model, self.replay)

    def make_optimizers(self):
        # SuperMimic's Adam path works on the Python 3.8 Isaac Gym stack.
        adam = torch.optim.Adam
        return {
            "actor": adam(self.model.actor.parameters(), lr=3e-4, betas=(0.9, 0.95)),
            "world": adam(self.world.parameters(), lr=4e-4),
            "imagined": adam(self.critic.parameters(), lr=4e-4),
            "real": adam(self.model.critic.parameters(), lr=4e-4),
        }

    def save(self):
        return snapshot(self.task, self.iteration, self.model, self.world, self.slow,
                        self.critic, self.optimizers)

    def world_loss(self, split):
        opt = self.options
        ratio = opt["impact_ratio"] if self.world.kick and split == "fit" else 0.
        window = self.replay.sample(opt["batch"], opt["window"] + 1, split=split,
                                    impact_ratio=ratio, fields=("state", "action", "boundary",
                                                               "contact", "context", "last_target", "offset"))
        # The real policy correction still uses the raw Gaussian draws in replay.
        window["action"], _ = motor_input(self.reward, window["action"], window, window["last_target"])
        net = self.world if split == "fit" else self.slow
        return net.loss(window, self.terrain, window["context"])

    def fit_world(self):
        losses = []
        for _ in range(self.options["batches"]):
            loss = self.world_loss("fit")
            optimize(loss, self.world, self.optimizers["world"])
            losses.append(loss.detach())
        ema(self.slow, self.world, 0.1)
        with torch.no_grad():
            return {"world/fit": torch.stack(losses).mean(),
                    "world/validation": self.world_loss("validation")}

    def imagine(self, start):
        state = State.unpack(start["state"])
        history = self.reward.start(start)
        obs, priv = [start["obs"]], [start["priv"]]
        actions, rewards, alive = [], [], []
        last = obs[0][:, 37:51]
        target = start["last_target"]
        buffer = start.get("ball_buffer")
        last_ball = start.get("relative")
        for _ in range(self.options["horizon"]):
            raw = self.model.actor(obs[-1])
            actions.append(raw)
            command, target = motor_input(self.reward, raw, start, target)
            nxt, logit = self.slow(state, command, self.terrain, start["context"])
            prob = logit.sigmoid() if logit is not None else None
            measured = None
            if self.world.kick:
                buffer, measured = advance_ball(buffer, nxt.ball, start["ball_index"])
                measured = torch.where(start["frozen"][:, None], start["frozen_ball"], measured)
            height = nxt.pos[:, 2] - self.terrain(nxt.pos)
            terms, survival, history, ball = self.reward.step(
                state, nxt, history, raw, last, prob, start, height, measured_ball=measured)
            next_obs, next_priv = observe(self.reward, nxt, history, start, raw, height,
                                          ball, last_ball, nxt.vel[:, 6:])
            rewards.append(sum(terms.values()))
            alive.append(survival)
            obs.append(next_obs)
            priv.append(next_priv)
            state, last, last_ball = nxt, self.reward.clip_action(raw), ball
        return torch.stack(obs), torch.stack(priv), actions, torch.stack(rewards), torch.stack(alive)

    def fit_policy(self, real):
        sampled = self.replay.sample(self.options["rollouts"], 1, recent=64)
        start = {k: v[0] for k, v in sampled.items()}
        path = self.imagine(start)
        opts = [self.optimizers[k] for k in ("actor", "imagined", "real")]
        stats = update_policy(self.model, self.critic, opts, real, self.collector.obs,
                              self.collector.priv, *path)
        stats["imagined_reward"] = path[3].detach().mean()
        stats["actor_lr"] = opts[0].param_groups[0]["lr"]
        return stats

    def step(self):
        steps = self.env.cfg["runner"]["horizon_length"]
        self.collector.collect(steps)
        self.iteration += 1
        stats = self.fit_world()
        real = self.replay.latest(steps, fields=("obs", "priv", "mean", "action", "reward", "done",
                                                "boundary", "contact"))
        stats.update(real_reward=real["reward"].mean(), done=real["done"].float().mean(),
                     boundary=real["boundary"].float().mean(), contact=real["contact"].float().mean())
        if self.iteration > self.options["model_only"]:
            stats.update(self.fit_policy(real))
        return stats

    def run(self, recorder):
        self.collector.collect(self.options["warmup_steps"])
        end = self.basic["max_iterations"]
        while self.iteration < end:
            stats = self.step()
            i = self.iteration
            recorder.record_statistics(stats, i)
            if i == 1 or i % 10 == 0 or i == end:
                print(f"{self.task} {i}/{end} " + " ".join(f"{k}={float(v):.5g}" for k, v in stats.items()),
                      flush=True)
            if i % self.env.cfg["runner"]["save_interval"] == 0 or i == end:
                recorder.save(self.save(), i)
