"""Validation-weighted empirical BRaG demonstrations, Eqs. 1–6."""

from dataclasses import dataclass
from itertools import combinations

import numpy as np
from scipy.optimize import linear_sum_assignment

from brag.learning import rollout, sharpe, train_stage
from brag.networks import PPO
from brag.portfolio import FEE, HMAX, StockTradingEnv, validate_trajectory
from brag.projection import nearest

EXPERTS = ("Bollinger", "CSMOM", "MA_crossover", "TSMOM", "PPO")


@dataclass
class Demonstrations:
    """Aligned pre-trade observations, integer fills and the final observation."""

    states: np.ndarray
    actions: np.ndarray
    diagnostics: dict
    terminal: np.ndarray


def performance_weights(scores):
    s = np.maximum(np.asarray(scores, dtype=float), 0.0)
    if not len(s) or not np.isfinite(s).all():
        raise ValueError("Invalid validation Sharpes")
    # Eq. 3 has no defined value if every Sharpe is nonpositive.
    return s / s.sum() if s.sum() else np.full_like(s, 1 / len(s))


def make_experts(train, validation, cfg, episodes):
    """Fit one PPO expert and score all five experts on the next calendar year."""
    if train.tickers != validation.tickers or train.dates[-1] >= validation.dates[0]:
        raise ValueError("Expert validation must follow training with identical asset order")
    agent = PPO(train, cfg)
    train_stage(agent, train, episodes, expert=True)
    strategies = [rollout(validation, rule=i) for i in range(4)] + [
        rollout(validation, agent.policy)
    ]
    return agent.policy, [sharpe(x.rewards) for x in strategies]


def _sliced_step(x, v, target, spectral):
    """Rank-coupled quantile loss and its back-projected descent direction."""
    projected = x @ v
    order = np.argsort(projected, axis=0, kind="stable")
    delta = np.take_along_axis(projected, order, axis=0) - target
    residual = np.empty_like(delta)
    np.put_along_axis(residual, order, delta, axis=0)
    return float(np.mean(delta**2)), (residual @ v.T) / spectral


def sliced(samples, weights, rng, directions=200, iterations=8):
    """Eq. 5. Use all empirical quantiles. The free inverse is an initializer."""
    if directions < 1 or iterations < 1:
        raise ValueError("Positive projection and iteration counts required")
    v = rng.normal(size=(samples.shape[2], directions))
    v /= np.linalg.norm(v, axis=0)
    target = sum(w * np.sort(x @ v, axis=0) for w, x in zip(weights, samples) if w > 0)
    x = np.tensordot(weights, samples, axes=1)
    spectral = np.linalg.eigvalsh(v.T @ v)[-1]
    history = []
    for i in range(iterations + 1):
        loss, direction = _sliced_step(x, v, target, spectral)
        history.append(loss)
        if i == iterations or loss < 1e-20:
            break
        x = x - direction
    return x, v, target, history


def _assignment(x, y):
    """Exact equal-mass empirical coupling. Use the matched rows for the cost."""
    cost = x @ y.T
    cost *= -2
    cost += np.sum(x * x, axis=1)[:, None]
    cost += np.sum(y * y, axis=1)[None, :]
    _, cols = linear_sum_assignment(cost)
    matched = y[cols]
    return float(np.sum((x - matched) ** 2) / len(x)), matched


def _joint_step(x, samples, weights):
    objective = 0.0
    update = np.zeros_like(x)
    for w, expert in zip(weights, samples):
        if w > 0:
            value, matched = _assignment(x, expert)
            objective += w * value
            update += w * matched
    return float(objective), x - update


def joint_refine(x, samples, weights, iterations):
    """Unconstrained fixed-support-count Eq. 4 diagnostic for small problems."""
    history = []
    for i in range(iterations + 1):
        cost, direction = _joint_step(x, samples, weights)
        history.append(cost)
        if i == iterations or np.max(np.abs(direction)) <= 1e-9:
            break
        x = x - direction
    return x, history


def _lower_bound(samples, weights):
    # Glue optimal couplings through any candidate barycenter, then use
    # the weighted variance identity. Each pair costs at least its own W2².
    return float(
        sum(
            weights[i] * weights[j] * _assignment(samples[i], samples[j])[0]
            for i, j in combinations(np.flatnonzero(weights), 2)
        )
    )


@dataclass
class _Path:
    states: np.ndarray
    actions: np.ndarray
    terminal: np.ndarray
    changed: int

    def encode(self, center, scale):
        return (np.column_stack((self.states, self.actions)) - center) / scale

    def holdings_after(self):
        n = self.actions.shape[1]
        return self.states[:, n + 1 : 2 * n + 1] + self.actions


def _replay(market, targets, *, holdings):
    """Eq. 6. Only portfolios reached by executing all previous fills may enter."""
    env = StockTradingEnv(market)
    states = []
    actions = []
    changed = 0
    for x in targets:
        p = env.portfolio()
        request = x - p.shares if holdings else x
        action = nearest(p, request)
        changed += int(not np.array_equal(action, np.rint(request)))
        states.append(env.state())
        actions.append(action)
        env.step(action)
    return _Path(np.stack(states), np.stack(actions), env.state(), changed)


def _holdings_step(path, direction, scale):
    """Pull a pair-space gradient back to post-trade holdings.

    Perturbing h[t+1] adds to a[t] and subtracts from a[t+1]. A change
    in cash spent at t propagates through all subsequent pre-trade states.
    Use zero subgradient of |a| at zero. Backtracking tests actual fees.
    """
    a = path.actions
    n = a.shape[1]
    g = direction / scale
    cash_suffix = np.cumsum(g[::-1, 0])[::-1] - g[:, 0]
    marginal = path.states[:, 1 : n + 1] * (1 + FEE * np.sign(a))
    orders = g[:, -n:] - cash_suffix[:, None] * marginal
    gradient = orders.copy()
    gradient[:-1] += g[1:, n + 1 : 2 * n + 1] - orders[1:]
    # Positive diagonal scaling for action and inventory units.
    diag = np.full_like(gradient, 1.0 / HMAX**2)
    diag[:-1] += 1.0 / HMAX**2 + 1.0 / scale[n + 1 : 2 * n + 1] ** 2
    return gradient / diag


def _local_proposal(market, path, shift):
    """Move one share at a time between adjacent dates on disjoint pairs.

    Each move follows the back-projected descent direction, restores baseline
    inventory on the second date, and leaves cash at least as high thereafter.
    """
    t = np.arange(0, len(shift) - 1, 2)
    positions = path.holdings_after()
    first, second = path.actions[t], path.actions[t + 1]
    direction = -np.sign(shift[t])

    def extra(days, orders, delta):
        return market.prices[days] * (delta + FEE * (abs(orders + delta) - abs(orders)))

    spent = extra(t, first, direction)
    valid = (
        market.tradable[t]
        & market.tradable[t + 1]
        & (positions[t] + direction >= 0)
        & (abs(first + direction) <= HMAX)
        & (abs(second - direction) <= HMAX)
        & (spent <= path.states[t + 1, 0, None])
        & (spent + extra(t + 1, second, -direction) <= 0)
    )
    strength = np.where(valid, abs(shift[t]), 0.0)
    j = strength.argmax(axis=1)
    rows = np.arange(len(t))
    take = strength[rows, j] > 0.5
    positions[t[take], j[take]] += direction[rows[take], j[take]]
    return _replay(market, positions, holdings=True)


def reconstruct(market, paths, scores, seed, *, directions=200, iterations=8, joint_iterations=0):
    """Sliced reconstruction with constrained descent on executable trajectories."""
    n = len(market.tickers)
    if len(paths) != len(scores) or len(paths) != len(EXPERTS) or joint_iterations < 0:
        raise ValueError("Invalid expert count or iteration budget")
    weights = performance_weights(scores)
    for path in paths:
        if (
            not np.array_equal(path.records.date.to_numpy(), market.dates[:-1])
            or not np.array_equal(path.states[:, 1 : n + 1], market.prices[:-1])
            or not np.array_equal(path.states[:, 2 * n + 1 :], market.features[:-1])
        ):
            raise ValueError("Expert date, state or asset order mismatch")
    # Rank matching happens in joint state-action space. Only the actions
    # and target holdings are used to rebuild portfolios on the actual dates.
    raw = np.stack([np.column_stack([p.states, p.fills]) for p in paths])
    active = weights > 0
    center = raw[active].mean(axis=(0, 1))
    scale = raw[active].std(axis=(0, 1))
    scale[scale < 1e-8] = 1.0
    center[-n:], scale[-n:] = 0.0, float(HMAX)
    samples = (raw - center) / scale
    x, v, target, free_loss = sliced(
        samples, weights, np.random.default_rng(seed), directions, iterations
    )
    spectral = np.linalg.eigvalsh(v.T @ v)[-1]

    def sliced_loss(path):
        return _sliced_step(path.encode(center, scale), v, target, spectral)

    def joint_loss(path):
        return _joint_step(path.encode(center, scale), samples, weights)

    # Two initializations of the same constrained problem. The second
    # controls the accumulation of rounding error in long histories.
    best = _replay(market, x[:, -n:] * HMAX, holdings=False)
    loss, step = sliced_loss(best)
    losses = [loss]
    accepted = ["sliced_requests"]
    desired = np.tensordot(weights, raw[:, :, n + 1 : 2 * n + 1] + raw[:, :, -n:], axes=1)
    candidate = _replay(market, desired, holdings=True)
    score, delta = sliced_loss(candidate)
    if score < loss:
        best, loss, step = candidate, score, delta
        losses.append(loss)
        accepted.append("weighted_holdings")

    # Recompute ranks after every actual replay. No state snapping or
    # independent row repairs are allowed after the final loss measurement.
    local = False
    for _ in range(iterations):
        shift = _holdings_step(best, step, scale)
        if loss < 1e-20 or np.max(np.abs(shift)) < 0.5:
            break
        if not local:
            candidate = _replay(market, best.holdings_after() - shift, holdings=True)
            score, delta = sliced_loss(candidate)
            local = score >= loss
        if local:
            # Large steps can create long runs of budget repairs. Switch
            # to adjacent-date unit moves, re-ranking after every sweep.
            candidate = _local_proposal(market, best, shift)
            score, delta = sliced_loss(candidate)
        if score >= loss:
            break
        best, loss, step = candidate, score, delta
        losses.append(loss)
        accepted.append("local_backprojection" if local else "backprojection")

    # Optional full empirical W2 refinement, also constrained. Preserve
    # the sliced improvement. Always evaluate Eq. 4 on the delivered pairs.
    objective, direction = joint_loss(best)
    joint = [objective]
    step_size = 1.0
    for _ in range(joint_iterations):
        shift = _holdings_step(best, direction, scale)
        if np.max(np.abs(shift)) * step_size < 0.5:
            break
        candidate = _replay(market, best.holdings_after() - step_size * shift, holdings=True)
        score, _ = sliced_loss(candidate)
        if score <= loss:
            value, delta = joint_loss(candidate)
            if value < objective:
                best, loss, objective, direction = candidate, score, value, delta
                losses.append(loss)
                accepted.append("joint_assignment")
                joint.append(objective)
                continue
        step_size *= 0.5

    check = validate_trajectory(market, best.states, best.actions, best.terminal)
    bound = _lower_bound(samples, weights)
    diagnostics = {
        "experts": list(EXPERTS),
        "validation_sharpe": scores,
        "weights": weights.tolist(),
        "equal_weight_fallback": bool(max(scores) <= 0),
        "directions": directions,
        "free_quantile_mse": free_loss,
        "quantile_mse": losses,
        "accepted_updates": accepted,
        "joint_w2_squared": joint,
        "joint_lower_bound": bound,
        "final_quantile_mse": loss,
        "projected_orders": best.changed,
        "seed": seed,
        **check,
    }
    return Demonstrations(best.states, best.actions, diagnostics, best.terminal)


def generate(market, policy, scores, seed, **kwargs):
    paths = [rollout(market, rule=i) for i in range(4)] + [rollout(market, policy)]
    return reconstruct(market, paths, scores, seed, **kwargs)
