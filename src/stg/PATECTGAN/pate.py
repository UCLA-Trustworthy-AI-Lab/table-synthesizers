"""PATE with Gaussian noise: the teachers, the votes and the privacy budget (#114).

Why it is private. Each row goes to one random teacher. One added or removed row changes
only that teacher, so it changes each vote count by a maximum of 1. Each count gets
Gaussian noise with the standard deviation sigma. The student sees only the noisy counts.

For Q labels, this is rho-zCDP with rho = Q / (2 sigma^2) (Bun and Steinke, 2016), and that
gives (epsilon, delta)-DP with epsilon = rho + 2 sqrt(rho ln(1/delta)). Q and sigma are
fixed before the training, so nothing about the budget depends on the votes.
"""
import math

import torch
from torch.nn import functional

LEAKY = 0.2


def zcdp_epsilon(rho: float, delta: float) -> float:
    return rho + 2 * math.sqrt(rho * math.log(1 / delta))


def vote_sigma(labels: int, epsilon: float, delta: float) -> float:
    """The noise for `labels` vote counts that together cost (epsilon, delta)."""
    log = math.log(1 / delta)
    root = epsilon / (math.sqrt(log + epsilon) + math.sqrt(log))  # = sqrt(rho)
    return math.sqrt(labels / 2) / root


def r1_penalty(score, rows, weight=1.0):
    """Push the gradient on `rows` to 0 (Mescheder et al., 2018). Without it, numeric columns collapse (#113)."""
    rows = rows.detach().requires_grad_(True)
    (gradient,) = torch.autograd.grad(score(rows).sum(), rows, create_graph=True)
    return weight / 2 * gradient.pow(2).sum(dim=-1)


class Teachers:
    """Many small networks, trained together. No operation mixes the data of two teachers."""

    def __init__(self, rows, owner, count, hidden, lr, generator):
        """:param owner: the teacher of each row. :param generator: a private source of random numbers"""
        self.count, self.width, self._generator = count, rows.shape[1], generator
        # The rows of teacher t are order[start[t]:start[t] + size[t]].
        self._rows = torch.cat([rows[torch.argsort(owner, stable=True)], torch.zeros_like(rows[:1])])
        self._size = torch.bincount(owner, minlength=count)
        self._start = torch.cumsum(self._size, 0) - self._size
        device, sizes = rows.device, [self.width, *hidden, 1]
        # All the teachers start with random weights that do not depend on the data.
        self.weights = [(torch.randn(count, i, o, device=device, generator=generator) * math.sqrt(2 / (i + o)))
                        .requires_grad_(True) for i, o in zip(sizes, sizes[1:])]
        self.biases = [torch.zeros(count, 1, o, device=device, requires_grad=True) for o in sizes[1:]]
        # Adam has a separate state for each weight, so it also keeps the teachers separate.
        self._optimizer = torch.optim.Adam(self.weights + self.biases, lr=lr, betas=(0.5, 0.9))

    def score(self, rows):
        """:param rows: (teachers, batch, width). :return: (teachers, batch)"""
        for i, (weight, bias) in enumerate(zip(self.weights, self.biases)):
            rows = torch.baddbmm(bias, rows, weight)
            if i < len(self.weights) - 1:
                rows = functional.leaky_relu(rows, LEAKY)
        return rows.squeeze(-1)

    def real_batch(self, size):
        """Rows for each teacher, only from its own part. A teacher with no rows gets a row of zeros."""
        # Always the same number of random draws, so one row cannot change the draws of another teacher.
        draw = torch.rand(self.count, size, device=self._rows.device, generator=self._generator)
        own = self._size.unsqueeze(1)
        index = self._start.unsqueeze(1) + torch.minimum((draw * own).long(), (own - 1).clamp(min=0))
        return self._rows[torch.where(own > 0, index, len(self._rows) - 1)]

    def step(self, fake):
        """One training step. :param fake: (teachers, batch, width)"""
        real = self.real_batch(fake.shape[1])
        loss = (functional.softplus(-self.score(real)) + functional.softplus(self.score(fake))
                + r1_penalty(self.score, real)).mean(dim=1).sum()  # a sum, so each teacher has its own gradient
        self._optimizer.zero_grad()
        loss.backward()
        self._optimizer.step()

    @torch.no_grad()
    def noisy_votes(self, fake, sigma):
        """The number of teachers that say "real" for each row, plus noise. This is the only private output."""
        votes = (self.score(fake.expand(self.count, -1, -1)) > 0).sum(dim=0)
        return votes + sigma * torch.randn(votes.shape, device=fake.device, generator=self._generator)
