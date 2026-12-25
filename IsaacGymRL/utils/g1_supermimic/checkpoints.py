"""Interoperate with single-frame PPO policies and SuperMimic training checkpoints."""

import torch


def load_checkpoint(path, device):
    return torch.load(path, map_location=device, weights_only=True)


@torch.no_grad()
def initialize_kick(mode, checkpoint, model, world):
    if mode not in ("policy", "dynamics") or not world.kick:
        raise ValueError("Expected G1_Ball with transfer mode policy or dynamics")
    if mode == "dynamics":
        if checkpoint.get("task") != "G1" or "world" not in checkpoint:
            raise ValueError("Dynamics transfer requires a G1 SuperMimic walk checkpoint")
        world.import_walk(checkpoint["world"], checkpoint["height_ref"])
    # PPO and SuperMimic share the same single-frame actor. Both critics start
    # fresh because G1_Ball estimates a different return from walking.
    actor = {k[len("actor."):]: v for k, v in checkpoint["model"].items() if k.startswith("actor.")}
    model.actor.load_state_dict(actor, strict=True)


def snapshot(task, iteration, model, world, slow, critic, optimizers):
    return dict(task=task, iteration=iteration, model=model.state_dict(),
                world=world.state_dict(), height_ref=world.z_ref, slow_world=slow.state_dict(),
                imagined_critic=critic.state_dict(),
                optimizers={name: opt.state_dict() for name, opt in optimizers.items()})


def restore(checkpoint, task, model, world, slow, critic, optimizers):
    if checkpoint.get("task") != task or "optimizers" not in checkpoint:
        raise ValueError("Resume requires a SuperMimic checkpoint of the same task")
    model.load_state_dict(checkpoint["model"])
    world.load_state_dict(checkpoint["world"])
    slow.load_state_dict(checkpoint["slow_world"])
    critic.load_state_dict(checkpoint["imagined_critic"])
    for name, opt in optimizers.items():
        opt.load_state_dict(checkpoint["optimizers"][name])
    return checkpoint["iteration"]
