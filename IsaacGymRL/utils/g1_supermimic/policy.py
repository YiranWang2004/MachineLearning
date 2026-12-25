"""SuperMimic path gradients, real-action correction and value regression."""

import torch

from .replay import td_lambda


def optimize(loss, network, optimizer, actor=False):
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(network.parameters(), 1.0, error_if_nonfinite=True)
    if actor:
        torch.nn.utils.clip_grad_value_(network.parameters(), 0.1)
    optimizer.step()


def path_gradient(actions, rewards, alive, bootstrap):
    """Derivative of the full return, including downstream actions and V(s_H)."""
    ret = bootstrap
    for i in reversed(range(len(actions))):
        ret = rewards[i] + 0.99 * alive[i] * ret
    direction = torch.stack(torch.autograd.grad(ret.mean(), actions))
    return direction, ret.detach().mean()


@torch.no_grad()
def actor_targets(imagined, actions, direction, real, noise, advantage, real_gradient=8.0):
    # Apply the path derivative only once. Inputs to the regression are fixed.
    rms = direction.square().mean().sqrt().clamp_min(1e-9)
    model_target = actions + direction * (noise / rms / real_gradient)
    mu = real["mean"]
    advantage = (advantage - advantage.mean()) / (advantage.std(unbiased=False) + 1e-6)
    real_target = mu + (real["action"] - mu) * advantage[..., None]
    x = torch.cat((imagined.flatten(0, 1), real["obs"].flatten(0, 1)))
    y = torch.cat((model_target.flatten(0, 1), real_target.flatten(0, 1)))
    return x, y


def fit_actor(actor, optimizer, x, y, real, noise, epochs=4, batches=8, target_kl=0.1):
    for _ in range(epochs):
        for ids in torch.randperm(len(x), device=x.device).chunk(batches):
            optimize((actor(x[ids]) - y[ids]).square().mean(), actor, optimizer, actor=True)
    with torch.no_grad():
        delta = (actor(real["obs"]) - real["mean"]) / noise
        kl = 0.5 * delta.square().sum(-1).mean()
        factor = (target_kl / (kl.item() + 1e-8)) ** 0.25
        for group in optimizer.param_groups:
            lr = group["lr"] * min(1.2, max(0.8, factor))
            group["lr"] = min(1e-3, max(1e-5, lr))
    return kl


@torch.no_grad()
def value_targets(critic, features, reward, alive):
    """Features include the final state for bootstrapping."""
    values = critic(features).squeeze(-1)
    targets = td_lambda(reward, alive, values).clamp(-15, 15)
    return targets, targets - values[:-1]


def fit_values(critic, optimizer, features, targets, alive=None, epochs=4, batches=4):
    x = features[:-1].detach().flatten(0, 1)
    y = targets.detach().flatten()
    if alive is None:
        weights = torch.ones_like(y)
    else:
        weights = torch.cat((torch.ones_like(alive[:1]), alive[:-1].detach())).cumprod(0).flatten()
    weights = weights / weights.sum().clamp_min(1)
    total = y.new_zeros(())
    for _ in range(epochs):
        chunks = torch.randperm(len(x), device=x.device).chunk(batches)
        for ids in chunks:
            error = critic(x[ids]).squeeze(-1) - y[ids]
            loss = (error.square() * weights[ids]).sum()
            optimize(loss * len(chunks), critic, optimizer)
            total += loss.detach()
    return total / epochs


def update_policy(model, imagined_critic, optimizers, real, next_obs, next_priv,
                  observations, privileged, actions, rewards, alive):
    """Pair one differentiable path batch with the latest on-policy PhysX rollout.

    The imagined frames include the final bootstrap state. Real done flags are
    episode ends, distinct from the dynamics replay mask for ball replacement.
    """
    actor_opt, critic_opt, real_opt = optimizers
    frames = torch.cat((observations, privileged), -1)
    with torch.no_grad():
        real_frames = torch.cat((real["obs"], real["priv"]), -1)
        last = torch.cat((next_obs, next_priv), -1)
        real_frames = torch.cat((real_frames, last[None]), 0)
        actual, advantage = value_targets(model.critic, real_frames, real["reward"],
                                          1 - real["done"].float())
        simulated, _ = value_targets(imagined_critic, frames, rewards, alive)
        noise = model.logstd.exp()
    # autograd.grad asks only for action derivatives. No critic parameter gets
    # a policy gradient, but the terminal state's value still contributes.
    bootstrap = imagined_critic(frames[-1]).squeeze(-1)
    direction, returns = path_gradient(actions, rewards, alive, bootstrap)
    x, y = actor_targets(observations[:-1], torch.stack(actions), direction, real, noise, advantage)
    kl = fit_actor(model.actor, actor_opt, x, y, real, noise)
    value_loss = fit_values(imagined_critic, critic_opt, frames, simulated, alive)
    real_loss = fit_values(model.critic, real_opt, real_frames, actual)
    return {"kl": kl, "path_return": returns, "path_grad": direction.norm(),
            "imagined_value_loss": value_loss, "real_value_loss": real_loss}
