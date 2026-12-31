"""Single-portfolio, integer-share simulator. All input actions use share units."""

from dataclasses import dataclass

import numpy as np

INITIAL_CASH = 1_000_000.0
HMAX = 100
FEE = 0.001
CASH_TOL = 1e-8  # Account currency units, shared with the order projection.


@dataclass(frozen=True)
class Portfolio:
    """Pre-trade account and market quantities used by the integer solver."""

    cash: float
    prices: np.ndarray
    shares: np.ndarray
    live: np.ndarray
    peak: float
    lower: np.ndarray
    limit: int = HMAX
    fee: float = FEE

    @property
    def value(self):
        return float(self.cash + self.prices @ self.shares)

    @property
    def bounds(self):
        return -np.minimum(self.shares, self.limit) * self.live, self.live.astype(int) * self.limit

    def cash_after(self, a):
        # Orders are signed shares. Sales can fund purchases on the same date.
        return float(self.cash - self.prices @ a - self.fee * (self.prices @ np.abs(a)))

    def feasible(self, a):
        lo, hi = self.bounds
        return (
            np.shape(a) == self.prices.shape
            and np.isfinite(a).all()
            and np.equal(a, np.rint(a)).all()
            and (a >= lo).all()
            and (a <= hi).all()
            and self.cash_after(a) >= -CASH_TOL
        )

    def fill(self, requested):
        """Greedy execution convention for the unfiltered experts only."""
        a = np.clip(np.rint(requested), *self.bounds).astype(np.int64)
        if self.cash_after(a) < -CASH_TOL:
            remaining = self.cash_after(np.minimum(a, 0))
            for i in np.argsort(-a, kind="stable"):
                if a[i] <= 0:
                    break
                unit = self.prices[i] * (1 + self.fee)
                a[i] = min(a[i], int((remaining + 1e-9) / unit))
                remaining -= a[i] * unit
        if not self.feasible(a):
            raise ArithmeticError("Invalid execution")
        return a


@dataclass(frozen=True)
class DecisionState:
    """Complete simulator state conditional on the fixed historical market.

    t indexes the current marks, quote mask, indicators and lagged forecast.
    Only observation() is visible to the actor, critic and discriminator.
    """

    t: int
    cash: float
    shares: np.ndarray
    peak: float

    def __post_init__(self):
        self.shares.setflags(write=False)

    def observation(self, market):
        return np.concatenate(
            ([self.cash], market.prices[self.t], self.shares, market.features[self.t])
        )

    def portfolio(self, market):
        return Portfolio(
            self.cash,
            market.prices[self.t],
            self.shares,
            market.tradable[self.t],
            self.peak,
            market.lower_returns[self.t],
        )

    def transition(self, market, executed):
        """Apply one order. A checked projection must never be changed here."""
        if self.t >= len(market.dates) - 1:
            raise RuntimeError("No transition after the last trading date")
        before = self.portfolio(market)
        a = np.asarray(executed)
        if not before.feasible(a):
            raise ValueError("Order violates cash, inventory, lot, quote or position limits")
        cash = max(0.0, before.cash_after(a))
        shares = self.shares + a.astype(np.int64)
        value = float(cash + market.prices[self.t + 1] @ shares)
        successor = DecisionState(self.t + 1, cash, shares, max(self.peak, value))
        return successor, (value - before.value) / before.value


class StockTradingEnv:
    def __init__(self, market):
        self.market = market
        self.n = len(market.tickers)
        self.reset()

    def reset(self):
        self.full_state = DecisionState(
            0, INITIAL_CASH, np.zeros(self.n, dtype=np.int64), INITIAL_CASH
        )
        return self.state()

    @property
    def t(self):
        return self.full_state.t

    @property
    def peak(self):
        return self.full_state.peak

    @property
    def cash(self):
        return self.full_state.cash

    @property
    def shares(self):
        return self.full_state.shares

    def state(self):
        return self.full_state.observation(self.market)

    def portfolio(self):
        return self.full_state.portfolio(self.market)

    def step(self, executed):
        self.full_state, reward = self.full_state.transition(self.market, executed)
        return self.state(), reward, self.t == len(self.market.dates) - 1


def validate_trajectory(market, states, actions, terminal):
    """Independent vectorized check including the last fill and its successor."""
    n, count = len(market.tickers), len(market.dates) - 1
    if (
        states.shape != (count, 10 * n + 1)
        or actions.shape != (count, n)
        or terminal.shape != (10 * n + 1,)
    ):
        raise ValueError("Wrong dimensions for the market")
    s = np.vstack([states, terminal])
    if (
        not np.isfinite(s).all()
        or not np.isfinite(actions).all()
        or not np.array_equal(s[:, 1 : n + 1], market.prices)
        or not np.array_equal(s[:, 2 * n + 1 :], market.features)
    ):
        raise ValueError("Invalid market observations")
    if (
        np.any(np.abs(actions) > HMAX)
        or np.any(actions != np.rint(actions))
        or np.any(actions[~market.tradable[:-1]] != 0)
    ):
        raise ValueError("Invalid action or missing quote")
    h = s[:, n + 1 : 2 * n + 1]
    if np.any(h[0] != 0) or np.any(h < 0) or not np.array_equal(np.diff(h, axis=0), actions):
        raise ValueError("Inventory transition mismatch")
    spent = np.sum(market.prices[:-1] * (actions + FEE * np.abs(actions)), axis=1)
    error = np.abs(s[1:, 0] - (s[:-1, 0] - spent))
    if s[0, 0] != INITIAL_CASH or np.any(s[:, 0] < 0) or error.max() > 1e-7:
        raise ValueError("Cash transition mismatch")
    return {
        "checked_rows": count,
        "max_cash_residual": float(error.max()),
        "terminal_value": float(s[-1, 0] + market.prices[-1] @ h[-1]),
    }
