"""Equation-level checks independent of the reference training results."""

import itertools
import unittest
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist

from brag.barycenter import reconstruct
from brag.learning import rollout
from brag.market import prepare
from brag.networks import discounted_returns, occupancy_weights, ppo_terms
from brag.portfolio import HMAX, Portfolio, StockTradingEnv, validate_trajectory
from brag.projection import DrawdownCBF
from tests.test_method import panel


class TheoryChecks(unittest.TestCase):
    def test_hidden_peak_and_transition(self):
        market = prepare(panel(40))
        env = StockTradingEnv(market)
        s = env.full_state
        higher = replace(s, peak=s.peak * 1.1)
        np.testing.assert_array_equal(s.observation(market), higher.observation(market))
        risk = DrawdownCBF()
        a = np.array([1, 2])
        self.assertGreater(
            risk.margin(s.portfolio(market), a), risk.margin(higher.portfolio(market), a)
        )
        expected, reward = s.transition(market, a)
        observed, actual, _ = env.step(a)
        self.assertEqual(actual, reward)
        self.assertEqual(expected.t, 1)
        self.assertEqual(expected.peak, env.peak)
        np.testing.assert_array_equal(expected.observation(market), observed)
        np.testing.assert_array_equal(s.shares, [0, 0])
        np.testing.assert_array_equal(expected.portfolio(market).lower, market.lower_returns[1])

    def test_discounted_occupancy_and_return(self):
        for gamma in (0.0, 0.5, 0.99, 1.0):
            expected = gamma ** np.arange(6)
            np.testing.assert_allclose(occupancy_weights(6, gamma), expected / expected.sum())
            rewards = np.arange(6)
            returns = discounted_returns(rewards, gamma)
            np.testing.assert_allclose(
                returns, [rewards[i:] @ expected[: 6 - i] for i in range(6)], rtol=1e-6
            )

    def test_scores_are_computed_on_final_pairs(self):
        market = prepare(panel(26))
        rng = np.random.default_rng(14)
        paths = []
        for _ in range(5):
            env = StockTradingEnv(market)
            states = []
            actions = []
            for _ in market.dates[:-1]:
                states.append(env.state())
                action = env.portfolio().fill(rng.integers(-90, 100, 2))
                actions.append(action)
                env.step(action)
            paths.append(
                SimpleNamespace(
                    states=np.asarray(states),
                    fills=np.asarray(actions),
                    records=pd.DataFrame({"date": market.dates[:-1]}),
                )
            )
        d = reconstruct(
            market,
            paths,
            [2, 1, 0, 1, -1],
            seed=64,
            directions=37,
            iterations=4,
            joint_iterations=3,
        )
        diag = d.diagnostics
        self.assertTrue((np.diff(diag["quantile_mse"]) <= 0).all())
        self.assertTrue((np.diff(diag["joint_w2_squared"]) <= 0).all())
        samples = np.stack([np.column_stack([p.states, p.fills]) for p in paths])
        w = np.array([0.5, 0.25, 0.0, 0.25, 0.0])
        center = samples[w > 0].mean(axis=(0, 1))
        spread = samples[w > 0].std(axis=(0, 1))
        spread[spread < 1e-8] = 1.0
        center[-2:] = 0.0
        spread[-2:] = HMAX
        x = (np.column_stack([d.states, d.actions]) - center) / spread
        dirs = np.random.default_rng(64).normal(size=(23, 37))
        dirs /= np.linalg.norm(dirs, axis=0)
        target = np.zeros((len(x), 37))
        objective = 0.0
        for weight, expert in zip(w, samples):
            points = (expert - center) / spread
            dist = cdist(x, points, metric="sqeuclidean")
            objective += weight * dist[linear_sum_assignment(dist)].mean()
            target += weight * np.sort(points @ dirs, axis=0)
        mse = np.mean((np.sort(x @ dirs, axis=0) - target) ** 2)
        self.assertAlmostEqual(mse, diag["final_quantile_mse"], places=13)
        self.assertEqual(diag["final_quantile_mse"], diag["quantile_mse"][-1])
        self.assertAlmostEqual(objective, diag["joint_w2_squared"][-1], places=12)
        self.assertGreaterEqual(objective + 1e-10, diag["joint_lower_bound"])
        for i in (0, 1, 3):
            damaged = d.states.copy()
            damaged[5, i] += 1
            with self.assertRaises(ValueError):
                validate_trajectory(market, damaged, d.actions, d.terminal)
        terminal = d.terminal.copy()
        terminal[0] += 1.0
        with self.assertRaises(ValueError):
            validate_trajectory(market, d.states, d.actions, terminal)

    def test_identical_experts_and_fractional_optimum(self):
        market = prepare(panel(2))
        state = StockTradingEnv(market).state()[None, :]
        dates = rollout(market, rule=0).records
        paths = [
            SimpleNamespace(states=state, fills=np.array([[i, 0]]), records=dates) for i in range(5)
        ]
        fixed = reconstruct(market, paths, [0, 0, 2, 0, 0], 4, directions=20)
        np.testing.assert_array_equal(fixed.actions, [[2, 0]])
        self.assertAlmostEqual(fixed.diagnostics["joint_w2_squared"][-1], 0.0)
        d = reconstruct(market, paths, [1, 1, 0, 0, 0], 4, directions=20)
        self.assertIn(d.actions[0, 0], (0, 1))
        self.assertEqual(d.actions[0, 1], 0)
        self.assertAlmostEqual(d.diagnostics["joint_lower_bound"], 0.25 / HMAX**2)
        self.assertAlmostEqual(d.diagnostics["joint_w2_squared"][-1], 0.5 / HMAX**2)

    def test_soft_penalty_and_raw_proposal(self):
        # An expensive request is both unaffordable and unsafe. Greedy
        # clipping before the CBF would give a different violation.
        market = prepare(panel(2))
        market = replace(
            market, prices=np.full((2, 2), 50000.0), lower_returns=np.full((2, 2), -0.10)
        )

        class Fixed:
            def train(self, flag):
                pass

            def propose(self, state, deterministic):
                return np.array([20, 20]), 0.0, 0.0, None

        risk = DrawdownCBF()
        path = rollout(market, Fixed(), cbf=risk, train=True)
        p = StockTradingEnv(market).portfolio()
        raw_margin = risk.margin(p, np.array([20, 20]))
        self.assertFalse(path.records.request_executable.iat[0])
        self.assertLess(raw_margin, 0.0)
        self.assertAlmostEqual(path.violation[0], -raw_margin)
        self.assertAlmostEqual(path.records.margin_before.iat[0], raw_margin)
        self.assertGreaterEqual(path.records.margin_after.iat[0], 0.0)
        self.assertEqual(
            path.records.squared_distance.iat[0], np.sum((path.fills - path.proposals) ** 2)
        )
        # Costs contribute a positive derivative to a minimized loss, hence
        # gradient descent reduces the probability of the violating request.
        old = torch.zeros(2)
        new = torch.tensor([0.0, np.log(2.0)], requires_grad=True)
        violation = torch.tensor([0.0, -raw_margin], requires_grad=True)
        _, penalty = ppo_terms(new, old, torch.zeros_like(old), violation, 0.2)
        penalty.backward()
        np.testing.assert_allclose(new.grad, [0.0, -raw_margin])
        self.assertIsNone(violation.grad)

    def test_new_peak_margin_and_empty_safe_set(self):
        p = Portfolio(
            50.0, np.array([10.0]), np.array([5]), np.ones(1, dtype=bool), 100.0, np.array([0.3])
        )
        risk = DrawdownCBF()
        raw = np.array([0])
        forecast = risk.predict(p, raw)
        self.assertGreater(forecast, p.peak)
        B = risk.barrier(forecast, max(forecast, p.peak))
        self.assertAlmostEqual(
            risk.margin(p, raw), B - (1 - risk.alpha) * risk.barrier(p.value, p.peak)
        )
        self.assertEqual(risk.project(p, raw)[1], "accepted")
        # If the demanded barrier exceeds its maximum no forecast can suffice.
        p = replace(p, peak=200.0, lower=np.array([4.0]))
        risk = DrawdownCBF(alpha=2.0)
        self.assertGreater(risk.floor(p), p.peak)
        self.assertLess(risk.margin(p, raw), 0.0)
        self.assertEqual(risk.project(p, raw)[1], "infeasible")

    def test_raw_projection_and_joint_constraints(self):
        risk = DrawdownCBF()
        rng = np.random.default_rng(1234)
        for _ in range(100):
            p = Portfolio(
                float(rng.uniform(1, 95)),
                rng.uniform(8, 55, 3),
                rng.integers(0, 5, 3),
                rng.random(3) > 0.1,
                250.0,
                rng.uniform(-0.18, 0.09, 3),
                limit=2,
            )
            p = replace(p, peak=max(p.peak, p.value))
            raw = rng.integers(-2, 3, 3)
            answer, status = risk.project(p, raw)
            self.assertTrue(p.feasible(answer))
            legal = [
                a
                for a in map(np.asarray, itertools.product(range(-2, 3), repeat=3))
                if p.feasible(a)
            ]
            safe = [a for a in legal if risk.margin(p, a) >= -1e-12]
            if not safe:
                self.assertEqual(status, "infeasible")
                self.assertAlmostEqual(
                    risk.margin(p, answer), max(risk.margin(p, a) for a in legal)
                )
            else:
                self.assertIn(status, ("projected", "accepted"))
                self.assertGreaterEqual(risk.margin(p, answer), -1e-12)
                self.assertEqual(
                    np.sum((answer - raw) ** 2), min(np.sum((a - raw) ** 2) for a in safe)
                )
