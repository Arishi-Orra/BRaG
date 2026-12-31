"""Shared rollouts for GAIL, PPO fine-tuning, validation and trading."""

from copy import deepcopy
from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch

from brag.networks import PPO, Discriminator
from brag.portfolio import HMAX, StockTradingEnv, validate_trajectory
from brag.projection import DrawdownCBF


@dataclass
class Trajectory:
    states: np.ndarray
    proposals: np.ndarray
    fills: np.ndarray
    logp: np.ndarray
    values: np.ndarray
    rewards: np.ndarray
    violation: np.ndarray
    masks: object
    records: pd.DataFrame


def rollout(market, policy=None, *, cbf=None, train=False, rule=None):
    """Collect one episode, keeping policy likelihoods separate from executed orders."""
    if (policy is None) == (rule is None):
        raise ValueError("Choose exactly one policy or trading rule")
    if policy is not None:
        policy.train(train)
    env = StockTradingEnv(market)
    state = env.state()
    states, proposals, fills, logp, values, rewards, violation, masks, rows = (
        [],
        [],
        [],
        [],
        [],
        [],
        [],
        [],
        [],
    )
    for t in range(len(market.dates) - 1):
        p = env.portfolio()
        if rule is not None:
            proposal, lp, value, mask = market.signals[t, rule].astype(int) * HMAX, 0.0, 0.0, None
        else:
            proposal, lp, value, mask = policy.propose(state, deterministic=not train)
        # The proposal is also the center of Eq. 16 and the action scored by PPO.
        physical = p.feasible(proposal)
        if cbf is None:  # unfiltered experts only
            action, status = p.fill(proposal), "expert"
            margin = final_margin = 0.0
        else:
            margin = cbf.margin(p, proposal)
            action, status = cbf.project(p, proposal)
            final_margin = cbf.margin(p, action)
        states.append(state)
        proposals.append(proposal)
        fills.append(action)
        logp.append(lp)
        values.append(value)
        if mask is not None:
            masks.append(mask)
        violation.append(max(-margin, 0.0))
        state, reward, done = env.step(action)
        rewards.append(reward)
        new = env.portfolio()
        rows.append(
            (
                market.dates[t],
                market.dates[t + 1],
                p.value,
                p.peak,
                new.value,
                reward,
                1 - new.value / new.peak,
                status,
                margin,
                final_margin,
                physical,
                int(np.sum(np.abs(action - proposal))),
                int(np.sum((action - proposal) ** 2)),
                p.fee * (p.prices @ np.abs(action)),
            )
        )
        if done:
            break
    records = pd.DataFrame(
        rows,
        columns=[
            "date",
            "next_date",
            "value",
            "peak",
            "next_value",
            "return",
            "drawdown",
            "filter",
            "margin_before",
            "margin_after",
            "request_executable",
            "adjustment_l1",
            "squared_distance",
            "fees",
        ],
    )
    return Trajectory(
        *(np.asarray(x) for x in (states, proposals, fills, logp, values, rewards, violation)),
        torch.stack(masks) if masks else None,
        records,
    )


def sharpe(r):
    sd = np.std(r, ddof=1) if len(r) > 1 else 0.0
    return float(np.sqrt(252) * np.mean(r) / sd) if sd > 1e-14 else 0.0


def realized_trades(trajectory, prices, fee):
    # A trade closes when a security is sold. Average cost and proceeds
    # both include commissions. Unclosed inventory is marked in NAV only.
    basis = np.zeros(prices.shape[1])
    held = np.zeros_like(basis)
    pnl = []
    for a, px in zip(trajectory.fills, prices):
        buy = a > 0
        sell = a < 0
        basis[buy] += a[buy] * px[buy] * (1 + fee)
        sold_basis = -a[sell] * basis[sell] / held[sell]
        pnl.extend((-a[sell] * px[sell] * (1 - fee) - sold_basis).tolist())
        basis[sell] -= sold_basis
        held += a
        basis[held == 0] = 0
    return np.asarray(pnl)


def metrics(path, market, cbf):
    """Check the trading ledger and summarize a single, non-overlapping episode."""
    from brag.portfolio import FEE

    pnl = realized_trades(path, market.prices, FEE)
    rows = path.records
    # Reconstruct the complete path again, independently of the environment.
    # The terminal observation is absent from the policy inputs.
    held = np.vstack([np.zeros((1, path.fills.shape[1])), path.fills.cumsum(axis=0)])
    spending = np.sum(market.prices[:-1] * (path.fills + FEE * np.abs(path.fills)), axis=1)
    cash = rows.value.iloc[0] - spending.cumsum()
    invalid = (
        (cash < -1e-7)
        | (held[1:] < 0).any(1)
        | (
            (np.abs(path.fills) > HMAX)
            | (path.fills != np.rint(path.fills))
            | ((path.fills != 0) & ~market.tradable[:-1])
        ).any(1)
    )
    if invalid.any():
        raise ArithmeticError("Executed portfolio failed financial verification")
    nav = cash + (held[1:] * market.prices[1:]).sum(axis=1)
    if not np.allclose(nav, rows.next_value, rtol=0, atol=1e-6):
        raise ArithmeticError("Independent accounting disagrees with recorded wealth")
    growth = rows.next_value.iloc[-1] / rows.value.iloc[0]
    excess = (rows.drawdown - cbf.maximum).clip(lower=0)
    annual = growth ** (252 / len(rows)) - 1
    daily = path.rewards
    downside = np.sqrt(np.mean(np.minimum(daily, 0) ** 2))
    # Evaluate the decay inequality a second time at realized next closes.
    previous_dd = 1 - rows.value / rows.peak
    bound = (1 - cbf.alpha) * previous_dd + cbf.alpha * cbf.maximum
    return {
        "cumulative_return_pct": float(100 * (growth - 1)),
        "annualized_return_pct": float(100 * annual),
        "calmar": float(annual / rows.drawdown.max()) if rows.drawdown.max() else None,
        "sortino": float(np.sqrt(252) * daily.mean() / downside) if downside else None,
        "volatility_pct": float(100 * np.sqrt(252) * daily.std(ddof=1)),
        "winning_sales": int((pnl > 0).sum()),
        "positive_days": int((daily > 0).sum()),
        "final_nav": float(rows.next_value.iloc[-1]),
        "total_fees": float(rows.fees.sum()),
        "post_cbf": int((rows.margin_after < -1e-12).sum()),
        "post_financial": int(invalid.sum()),
        "realized_condition": int((rows.drawdown > bound + 1e-12).sum()),
        "unique_requests": len(np.unique(path.proposals, axis=0)),
        "unique_fills": len(np.unique(path.fills, axis=0)),
        "sharpe": sharpe(path.rewards),
        "max_drawdown_pct": float(100 * rows.drawdown.max()),
        "win_ratio_pct": float(100 * np.mean(pnl > 0)) if len(pnl) else None,
        "closed_trades": len(pnl),
        "decisions": len(rows),
        "triggers": int((rows.margin_before < -1e-12).sum()),
        "physical_violations": int((~rows.request_executable).sum()),
        "projections": int((rows["filter"] == "projected").sum()),
        "infeasible": int((rows["filter"] == "infeasible").sum()),
        "drawdown_breach_days": int((excess > 1e-12).sum()),
        "max_excess_pp": float(100 * excess.max()),
    }


def barrier(cfg):
    return DrawdownCBF(cfg.maximum, cfg.alpha)


def train_stage(agent, market, count, *, validation=None, demonstrations=None, expert=False):
    """One full chronological episode per update. Validation never updates weights."""
    if count < 1:
        raise ValueError("At least one update is required")
    if demonstrations is not None:
        # Validate even if a caller supplied its own data without using the cache.
        validate_trajectory(
            market, demonstrations.states, demonstrations.actions, demonstrations.terminal
        )
    disc = Discriminator(agent.policy) if demonstrations is not None else None
    risk = None if expert else barrier(agent.cfg)
    logs = []
    best, best_episode, best_state = -np.inf, count, None
    for episode in range(1, count + 1):
        stage = "PPO expert" if expert else ("GAIL" if disc else "PPO")
        print(f"{stage} episode {episode}/{count}", flush=True)
        path = rollout(market, agent.policy, cbf=risk, train=True)
        rewards = disc.update(demonstrations, path) if disc else path.rewards
        loss = agent.update(path, rewards)
        record = {
            "episode": episode,
            "steps": len(path.rewards),
            "loss": loss,
            "average_penalty": float(path.violation.mean()),
            "triggers": int((path.records.margin_before < -1e-12).sum()),
            "physical_violations": int((~path.records.request_executable).sum()),
            "projected": int((path.records["filter"] == "projected").sum()),
            "infeasible": int((path.records["filter"] == "infeasible").sum()),
        }
        if validation is not None:
            val = rollout(validation, agent.policy, cbf=risk)
            score = float(val.records.next_value.iloc[-1] / val.records.value.iloc[0] - 1)
            record.update(validation_return=score, validation_sharpe=sharpe(val.rewards))
            if score > best:
                best, best_episode = score, episode
                best_state = deepcopy(agent.policy.state_dict())
        logs.append(record)
    if best_state is not None:
        agent.policy.load_state_dict(best_state)
    return best_episode, logs


def fit(
    train, fine, demos, cfg, gail_epochs, fine_epochs, *, gail_validation=None, fine_validation=None
):
    # Carry the learned weights into the second stage, but reset Adam.
    # Both stages use the pretraining normalizer, including during validation.
    initial = PPO(train, cfg)
    g, pre = train_stage(
        initial, train, gail_epochs, validation=gail_validation, demonstrations=demos
    )
    tuned = PPO(train, cfg)
    tuned.policy.load_state_dict(initial.policy.state_dict())
    f, post = train_stage(tuned, fine, fine_epochs, validation=fine_validation)
    return initial.policy, tuned.policy, {"gail": pre, "fine": post, "selected": [g, f]}
