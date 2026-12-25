"""SuperMimic sequence replay. A row stores pre-step values and that step's outcome."""

import torch


class Replay:
    def __init__(self, length, n, device):
        self.length = length
        self.n = n
        self.device = device
        self.steps = 0
        self.data = {}
        self.last_touch = torch.full((n,), -1, device=device, dtype=torch.long)
        self.cut = n - n // 16  # last 1/16 of slots reserved for world model validation

    @torch.no_grad()
    def add(self, *, contact, boundary, **fields):
        fields.update(contact=contact, boundary=boundary)
        if not self.data:
            self.data = {k: v.new_empty((self.length,) + v.shape) for k, v in fields.items()}
        for name, buffer in self.data.items():
            buffer[self.steps % self.length].copy_(fields[name])
        self.last_touch.masked_fill_(contact.bool() & ~boundary.bool(), self.steps)
        self.steps += 1

    def sample(self, batch, length, split=None, recent=None, impact_ratio=0.0, fields=None):
        """Sample chronological windows without crossing the ring's write head."""
        start = max(0, self.steps - min(self.length, recent or self.length))
        last = self.steps - length
        low, high = {"fit": (0, self.cut), "validation": (self.cut, self.n),
                     None: (0, self.n)}[split]
        if last < start or length < 1 or low == high:
            raise ValueError("Insufficient replay history or empty environment split")
        rows = torch.randint(start, last + 1, (batch,), device=self.device)
        ids = torch.randint(low, high, (batch,), device=self.device)
        count = int(batch * impact_ratio)
        if count and length > 1:
            hits = self.last_touch[low:high]
            valid = ((hits >= start) & (hits < self.steps - 1)).nonzero().flatten()
            if valid.numel():
                chosen = valid[torch.randint(valid.numel(), (count,), device=self.device)]
                offset = torch.randint(length - 1, (count,), device=self.device)
                rows[:count] = (hits[chosen] - offset).clamp(min=start, max=last)
                ids[:count] = chosen + low
        index = (rows[None] + torch.arange(length, device=self.device)[:, None]) % self.length
        return {k: self.data[k][index, ids] for k in (fields or self.data)}

    def latest(self, steps, fields=None):
        if steps > min(self.steps, self.length):
            raise ValueError("Requested rollout is no longer in replay")
        idx = torch.arange(self.steps - steps, self.steps, device=self.device) % self.length
        return {k: self.data[k][idx] for k in (fields or self.data)}


def td_lambda(rewards, alive, values, gamma=0.99, lam=0.95):
    ret = values[-1]
    targets = []
    for i in reversed(range(len(rewards))):
        ret = rewards[i] + gamma * alive[i] * torch.lerp(values[i + 1], ret, lam)
        targets.append(ret)
    return torch.stack(targets[::-1])


@torch.no_grad()
def ema(target, online, rate):
    for dst, src in zip(target.parameters(), online.parameters()):
        dst.lerp_(src, rate)
