"""Discrete actor–critic and the policy-positive discriminator from Eqs. 7–9."""

import math
from dataclasses import dataclass

import numpy as np
import torch
from torch import nn
from torch.distributions import Categorical
from torch.nn import functional as F

from brag.portfolio import HMAX, INITIAL_CASH


@dataclass(frozen=True)
class Settings:
    """Defaults for the PPO expert. The BRaG policy uses configs/default.json."""

    hidden: int = 64
    layers: int = 2
    activation: str = "tanh"
    learning_rate: float = 0.0004
    dropout: float = 0.0
    gamma: float = 0.99
    epochs: int = 5
    value_weight: float = 0.25
    entropy_weight: float = 0.01
    penalty_weight: float = 0.05
    clip: float = 0.2
    disc_hidden: int = 64
    disc_layers: int = 2
    disc_activation: str = "tanh"
    disc_dropout: float = 0.0
    disc_epochs: int = 5
    disc_lr: float = 0.001
    batch: int = 128
    window: int = 20
    kappa: float = 1.0
    maximum: float = 0.20
    alpha: float = 0.10


ACT = {"tanh": nn.Tanh, "relu": nn.ReLU, "sigmoid": nn.Sigmoid}


def tensor(x):
    return torch.as_tensor(np.asarray(x), dtype=torch.float32)


def state_stats(market):
    # Only fitted on pretraining dates. A shared transformation is used for
    # both sides of the discriminator and stored with the policy.
    n = len(market.tickers)
    x = np.concatenate([market.prices, market.features], axis=1)
    loc, scale = x.mean(0), x.std(0).clip(min=1e-3)
    center = np.r_[0.0, loc[:n], np.zeros(n), loc[n:]]
    spread = np.r_[INITIAL_CASH, scale[:n], np.maximum(HMAX, INITIAL_CASH / n / loc[:n]), scale[n:]]
    return tensor(center), tensor(spread)


class ActorCritic(nn.Module):
    """A shared encoder predicts a state value and one discrete order per asset.

    The joint proposal factorizes conditional on the observation. Cash and
    risk constraints couple the components when the order is executed.
    """

    def __init__(self, stats, n, cfg):
        super().__init__()
        self.cfg = cfg
        self.n = n
        self.register_buffer("center", stats[0])
        self.register_buffer("spread", stats[1])
        self.register_buffer("lots", torch.arange(-HMAX, HMAX + 1, dtype=torch.float32))
        self.encoder = nn.ModuleList()
        width = len(self.center)
        for _ in range(cfg.layers):
            self.encoder.append(nn.Sequential(nn.Linear(width, cfg.hidden), ACT[cfg.activation]()))
            width = cfg.hidden
        self.actor = nn.Linear(width, n)
        self.logscale = nn.Parameter(torch.full((n,), math.log(25.0)))
        self.critic = nn.Linear(width, 1)
        nn.init.orthogonal_(self.actor.weight, gain=0.05)
        nn.init.zeros_(self.actor.bias)

    def masks(self, size):
        if not self.training or self.cfg.dropout == 0:
            return None
        # Save the realized mask with the transition for the PPO likelihood.
        x = torch.ones(size, self.cfg.layers, self.cfg.hidden)
        return F.dropout(x, self.cfg.dropout, training=True)

    def forward(self, states, masks=None):
        x = (states - self.center) / self.spread
        for i, layer in enumerate(self.encoder):
            x = layer(x)
            if masks is not None:
                x = x * masks[:, i]
        mean = HMAX * self.actor(x).tanh()
        scale = self.logscale.clamp(math.log(1.0), math.log(HMAX)).exp()
        # A categorical distribution on every integer from -m to m. There
        # is no continuous density or post-hoc tanh likelihood correction.
        logits = -0.5 * ((self.lots - mean[..., None]) / scale[:, None]).square()
        return Categorical(logits=logits, validate_args=False), self.critic(x).squeeze(-1)

    @torch.no_grad()
    def propose(self, state, deterministic=False):
        masks = self.masks(1)
        dist, value = self(tensor(state)[None, :], masks)
        index = dist.mode if deterministic else dist.sample()
        logp = dist.log_prob(index).sum(-1)
        return (
            (index[0] - HMAX).numpy(),
            logp.item(),
            value.item(),
            None if masks is None else masks[0],
        )

    def score(self, states, actions, masks=None):
        dist, values = self(states, masks)
        logp = dist.log_prob(actions.long() + HMAX).sum(-1)
        return logp, dist.entropy().sum(-1), values


def occupancy_weights(size, gamma):
    """Eq. 2 on a terminating path, normalized for sampling in Eq. 7."""
    if size < 1 or not 0 <= gamma <= 1:
        raise ValueError("Invalid path length or discount")
    if gamma == 0:
        w = torch.zeros(size, dtype=torch.float64)
        w[0] = 1
        return w
    return torch.softmax(torch.arange(size, dtype=torch.float64) * math.log(gamma), 0)


def discounted_returns(rewards, gamma):
    out = np.empty(len(rewards), dtype=np.float32)
    running = 0.0
    for i in reversed(range(len(out))):
        running = float(rewards[i]) + gamma * running
        out[i] = running
    return tensor(out)


def ppo_terms(new, old, advantage, violation, clip):
    """Eq. 17 and the soft CBF cost, both on the sampled raw request u.

    Minimize -L_clip + lambda * mean(ratio(u) * max(0, -margin(u))).
    The proposal likelihood stays differentiable when execution is discrete.
    """
    if new.ndim != 1 or not (new.shape == old.shape == advantage.shape == violation.shape):
        raise ValueError("PPO requires exactly one scalar per transition")
    ratio = (new - old.detach()).exp()
    clipped = ratio.clamp(1 - clip, 1 + clip)
    surrogate = torch.minimum(ratio * advantage, clipped * advantage)
    # Score-function estimate of the expected positive barrier shortfall.
    # This differentiates through proposal probability, not the integer solver.
    penalty = (ratio * violation.detach()).mean()
    return -surrogate.mean(), penalty


class PPO:
    """Optimize the raw proposal likelihood using rewards from the executed path."""

    def __init__(self, market, cfg):
        self.cfg = cfg
        self.policy = ActorCritic(state_stats(market), len(market.tickers), cfg)
        self.optimizer = torch.optim.Adam(self.policy.parameters(), lr=cfg.learning_rate)

    def update(self, trajectory, rewards):
        c = self.cfg
        states = tensor(trajectory.states)
        actions = torch.as_tensor(trajectory.proposals, dtype=torch.long)
        old = tensor(trajectory.logp)
        masks = trajectory.masks
        violation = tensor(trajectory.violation)
        returns = discounted_returns(rewards, c.gamma)
        advantage = returns - tensor(trajectory.values)
        advantage = (advantage - advantage.mean()) / (advantage.std(unbiased=False) + 1e-8)
        losses = []
        self.policy.train()
        for _ in range(c.epochs):
            for ix in torch.randperm(len(states)).split(c.batch):
                new, entropy, values = self.policy.score(
                    states[ix], actions[ix], None if masks is None else masks[ix]
                )
                actor, barrier = ppo_terms(new, old[ix], advantage[ix], violation[ix], c.clip)
                loss = (
                    actor
                    + c.value_weight * F.mse_loss(values, returns[ix])
                    + c.penalty_weight * barrier
                    - c.entropy_weight * entropy.mean()
                )
                self.optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.policy.parameters(), 0.5, error_if_nonfinite=True)
                self.optimizer.step()
                losses.append(loss.item())
        return float(np.mean(losses))


class Discriminator(nn.Module):
    """Give a high logit to policy fills and a low logit to pseudo-expert fills."""

    def __init__(self, policy):
        super().__init__()
        cfg = policy.cfg
        self.cfg = cfg
        self.register_buffer("center", policy.center.clone())
        self.register_buffer("spread", policy.spread.clone())
        parts = []
        width = len(self.center) + policy.n
        for _ in range(cfg.disc_layers):
            parts.extend(
                [
                    nn.Linear(width, cfg.disc_hidden),
                    ACT[cfg.disc_activation](),
                    nn.Dropout(cfg.disc_dropout),
                ]
            )
            width = cfg.disc_hidden
        self.net = nn.Sequential(*parts, nn.Linear(width, 1))
        self.opt = torch.optim.Adam(self.parameters(), lr=cfg.disc_lr)

    def forward(self, state, action):
        pairs = torch.cat([(state - self.center) / self.spread, action / HMAX], dim=-1)
        return self.net(pairs).squeeze(-1)  # policy logit

    @staticmethod
    def pairs(states, actions, indices):
        if len(states) != len(actions):
            raise ValueError("Mismatched occupancy samples")
        return states[indices], actions[indices]

    def update(self, expert, trajectory):
        c = self.cfg
        self.train()
        e = (tensor(expert.states), tensor(expert.actions))
        p = (tensor(trajectory.states), tensor(trajectory.fills))

        ew = occupancy_weights(len(e[0]), c.gamma)
        pw = occupancy_weights(len(p[0]), c.gamma)
        for _ in range(c.disc_epochs):
            for start in range(0, len(p[0]), c.batch):
                size = min(c.batch, len(p[0]) - start)
                ep = self.pairs(*e, torch.multinomial(ew, size, replacement=True))
                pol = self.pairs(*p, torch.multinomial(pw, size, replacement=True))
                loss = F.softplus(-self(*pol)).mean() + F.softplus(self(*ep)).mean()
                self.opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.parameters(), 1.0, error_if_nonfinite=True)
                self.opt.step()
        self.eval()
        with torch.no_grad():
            return F.softplus(-self(*p)).numpy()  # -log D(policy), Eq. 8
