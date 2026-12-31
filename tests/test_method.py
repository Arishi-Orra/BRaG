"""Synthetic checks for causal features, portfolio accounting and policy learning."""

import itertools
import unittest
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch

from brag.barycenter import joint_refine, performance_weights, sliced
from brag.experiment import seed_all
from brag.learning import realized_trades, rollout
from brag.market import prepare
from brag.networks import PPO, Discriminator, Settings, ppo_terms, tensor
from brag.portfolio import FEE, Portfolio, StockTradingEnv
from brag.projection import DrawdownCBF, best_effort, nearest


def panel(days=20):
    dates = pd.date_range("2019-01-01", periods=days).strftime("%Y-%m-%d")
    return pd.DataFrame(
        [
            (d, s, x + i + np.sin(i))
            for i, d in enumerate(dates)
            for s, x in (("X", 10.0), ("Y", 21.0))
        ],
        columns=["date", "tic", "close"],
    ).assign(high=lambda t: t.close + 1, low=lambda t: t.close - 1)


class MarketTests(unittest.TestCase):
    def test_state_cost_reward_and_termination(self):
        m = prepare(panel(2))
        env = StockTradingEnv(m)
        self.assertEqual(env.state().shape, (21,))
        action = np.array([2, 3])
        _, reward, done = env.step(action)
        expected = 1e6 - (1 + FEE) * m.prices[0] @ action + m.prices[1] @ action
        self.assertAlmostEqual(reward, (expected - 1e6) / 1e6)
        self.assertTrue(done)
        self.assertEqual(env.peak, max(expected, 1e6))
        with self.assertRaises(RuntimeError):
            env.step(action)

    def test_features_have_no_future_inputs(self):
        df = panel(80)
        a = prepare(df)
        df.loc[df.index >= 100, ["close", "low", "high"]] *= 100
        b = prepare(df)
        for field in ("lower_returns", "features", "signals"):
            np.testing.assert_allclose(getattr(a, field)[:50], getattr(b, field)[:50])
        r = a.prices[29:49] / a.prices[28:48] - 1
        np.testing.assert_allclose(a.lower_returns[49], r.mean(0) - r.std(0))

    def test_missing_quotes(self):
        df = panel()
        df.loc[2, "close"] = 0.0
        m = prepare(df)
        self.assertEqual(m.prices[1, 0], m.prices[0, 0])
        env = StockTradingEnv(m)
        env.step(np.array([1, 0]))
        for qty in [1, -1]:
            with self.assertRaises(ValueError):
                env.step(np.array([qty, 0]))
        self.assertEqual(env.portfolio().fill([100, 0])[0], 0)
        df.loc[0, "close"] = np.nan
        with self.assertRaises(ValueError):
            prepare(df)

    def test_trade_win_ratio_counts_only_sales(self):
        path = SimpleNamespace(fills=np.array([[1, 1], [0, -1], [-1, 0]]))
        pnl = realized_trades(path, np.array([[10, 20], [18, 18], [12, 20]]), FEE)
        np.testing.assert_allclose(pnl, [-2 - 38 * FEE, 2 - 22 * FEE])


class RiskTests(unittest.TestCase):
    def test_exact_valuation(self):
        p = Portfolio(
            500.0,
            np.array([20.0, 10.0]),
            np.array([5, 7]),
            np.ones(2, bool),
            900.0,
            np.array([-0.05, 0.02]),
        )
        a = np.array([-3, 4])
        risk = DrawdownCBF()
        value = 500 + 60 - 40 - 0.001 * 100 + 19 * 2 + 10.2 * 11
        self.assertAlmostEqual(risk.predict(p, a), value)
        expected = risk.barrier(value, 900.0) - 0.9 * risk.barrier(p.value, 900.0)
        self.assertAlmostEqual(risk.margin(p, a), expected)

    def test_active_constraint_and_impossible_case(self):
        risk = DrawdownCBF()
        p = Portfolio(
            100.0, np.array([10.0]), np.array([0]), np.ones(1, bool), 100.0, np.array([-0.1])
        )
        a, status = risk.project(p, np.array([5]))
        self.assertEqual((a.item(), status), (1, "projected"))
        p = replace(p, peak=200.0)
        a, status = risk.project(p, np.array([5]))
        self.assertEqual((a.item(), status), (0, "infeasible"))
        self.assertLess(risk.margin(p, a), 0)

    def test_integer_projection_exhaustive(self):
        rng = np.random.default_rng(812)
        risk = DrawdownCBF()
        for _ in range(40):
            p = Portfolio(
                float(rng.uniform(10, 90)),
                rng.uniform(10, 50, 3),
                rng.integers(0, 5, 3),
                rng.random(3) > 0.1,
                220.0,
                rng.uniform(-0.15, 0.06, 3),
                limit=2,
            )
            target = rng.uniform(-3, 3, 3)
            legal = [
                np.array(a)
                for a in itertools.product(range(-2, 3), repeat=3)
                if p.feasible(np.array(a))
            ]
            for cbf in [None, risk]:
                possible = [a for a in legal if cbf is None or risk.margin(p, a) >= -1e-12]
                answer = nearest(p, target, cbf)
                if not possible:
                    self.assertIsNone(answer)
                    self.assertAlmostEqual(
                        risk.margin(p, best_effort(p)), max(risk.margin(p, x) for x in legal)
                    )
                else:
                    self.assertTrue(any(np.array_equal(answer, x) for x in possible))
                    self.assertAlmostEqual(
                        np.sum((answer - target) ** 2),
                        min(np.sum((x - target) ** 2) for x in possible),
                    )


class LearningTests(unittest.TestCase):
    def setUp(self):
        seed_all(123)

    def test_weights_and_identical_expert_fixed_point(self):
        np.testing.assert_allclose(performance_weights([-1, 0, 2, 3]), [0, 0, 0.4, 0.6])
        np.testing.assert_allclose(performance_weights([-2, 0]), [0.5, 0.5])
        rng = np.random.default_rng(1)
        x = rng.normal(size=(13, 8))
        y, _, _, _ = sliced(np.stack([x, x[::-1]]), np.array([1.0, 0.0]), rng, 32)
        np.testing.assert_allclose(x, y)
        y, _, _, _ = sliced(np.stack([x, x]), np.array([0.3, 0.7]), rng, 32)
        np.testing.assert_allclose(x, y)

    def test_transport_objectives(self):
        rng = np.random.default_rng(2)
        x = rng.normal(size=(4, 20, 8))
        w = np.full(4, 0.25)
        y, _, _, loss = sliced(x, w, rng, 32, 5)
        self.assertTrue((np.diff(loss) <= 1e-12).all())
        _, objective = joint_refine(y, x, w, 3)
        self.assertTrue((np.diff(objective) <= 1e-10).all())

    def test_same_action_and_no_broadcasting(self):
        m = prepare(panel())
        agent = PPO(m, Settings(dropout=0.25))
        path = rollout(m, agent.policy, cbf=DrawdownCBF(), train=True)
        new, _, _ = agent.policy.score(
            tensor(path.states), torch.tensor(path.proposals), path.masks
        )
        old = tensor(path.logp)
        torch.testing.assert_close((new - old).exp(), torch.ones_like(new), atol=1e-5, rtol=1e-5)
        advantage = torch.randn_like(old)
        with self.assertRaises(ValueError):
            ppo_terms(new, old, advantage[:, None], tensor(path.violation), 0.2)
        _, penalty = ppo_terms(new, old, advantage, torch.ones_like(old) * 0.1, 0.2)
        penalty.backward()
        self.assertGreater(agent.policy.actor.weight.grad.norm().item(), 0.0)
        self.assertEqual(len(path.fills), len(m.dates) - 1)
        self.assertAlmostEqual(np.prod(1 + path.rewards), path.records.next_value.iloc[-1] / 1e6)

    def test_discriminator_pairing_and_reward(self):
        x = torch.arange(21)
        s, a = Discriminator.pairs(x, 3 * x, torch.randperm(len(x)))
        torch.testing.assert_close(3 * s, a)
        m = prepare(panel())
        cfg = Settings(epochs=1, disc_epochs=1)
        ag = PPO(m, cfg)
        path = rollout(m, ag.policy, cbf=DrawdownCBF(), train=True)
        d = Discriminator(ag.policy)
        e = SimpleNamespace(states=path.states, actions=path.fills)
        rewards = d.update(e, path)
        logits = d(tensor(path.states), tensor(path.fills))
        np.testing.assert_allclose(
            rewards, (-torch.log(torch.sigmoid(logits))).detach().numpy(), rtol=1e-5
        )
        self.assertTrue(np.isfinite(ag.update(path, rewards)))
