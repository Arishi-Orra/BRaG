"""Eq. 16 and demonstration repair at exact cash and predicted-wealth limits."""

import unittest
from fractions import Fraction
from itertools import product

import numpy as np

from brag.portfolio import Portfolio
from brag.projection import DrawdownCBF, nearest


def account(cash, prices, lower):
    n = len(prices)
    return Portfolio(
        float(cash),
        np.array(prices, dtype=float),
        np.zeros(n, dtype=int),
        np.ones(n, dtype=bool),
        float(cash),
        np.array(lower, dtype=float),
    )


class ProjectionBoundaries(unittest.TestCase):
    def test_exact_budget_and_one_cent_controls(self):
        risk = DrawdownCBF()
        for q in range(1, 100):
            for cents in (-1, 0, 1):
                # Exactly 1,001 per share, including commission.
                p = account(1001 * q + Fraction(cents, 100), [1000], [0])
                expected = q - (cents < 0)
                with self.subTest(affordable_at_equality=q, cents=cents):
                    action, status = risk.project(p, [q + 1])
                    self.assertEqual(status, "projected")
                    self.assertEqual(action.item(), expected)
                    self.assertEqual(nearest(p, [q + 1]).item(), expected)
                    self.assertTrue(p.feasible(action))
                    self.assertGreaterEqual(risk.margin(p, action), -1e-12)

    def test_barrier_equality_and_one_cent_controls(self):
        risk = DrawdownCBF()
        for cash, price, lower, request in (
            (210, 100, Fraction(-41, 1000), 2),
            (1_000_000, 10_000, Fraction(1, 1000) - Fraction(2, 22), 23),
        ):
            for cents in (-1, 0, 1):
                wealth = cash + Fraction(cents, 100)
                p = account(wealth, [price], [lower])
                # At the running peak the default barrier requires 98% of wealth.
                # Enumerate using rational numbers independent of the float solver.
                allowed = [
                    q
                    for q in range(101)
                    if price * q * Fraction(1001, 1000) <= wealth
                    and wealth + price * q * (lower - Fraction(1, 1000))
                    >= wealth * Fraction(98, 100)
                ]
                expected = min(allowed, key=lambda q: (request - q) ** 2)
                with self.subTest(cash=cash, cents=cents):
                    action, status = risk.project(p, [request])
                    self.assertEqual(status, "projected")
                    self.assertEqual(action.item(), expected)
                    self.assertTrue(p.feasible(action))
                    self.assertGreaterEqual(risk.margin(p, action), -1e-12)

    def test_accumulated_roundoff_on_large_request(self):
        # The exact cost of one share is 8,006,495.497. Summing 99
        # reductions from the request incurs more than 1e-8 of roundoff.
        for cents in (-1, 0, 1):
            with self.subTest(cents=cents):
                p = account(Fraction(8006495497, 1000) + Fraction(cents, 100), [7998497], [0])
                self.assertEqual(nearest(p, [100]).item(), int(cents >= 0))

    def test_budget_equality_in_residual_cover(self):
        # Reducing each buy by one share is closer than
        # dropping both units of the expensive asset. The greedy prefix
        # misses this combination, so the residual search must consider it.
        for cents in (-1, 0, 1):
            cash = 5005 + Fraction(cents, 100)
            p = account(cash, [4000, 1000], [0, 0])
            legal = [
                np.array([i, j])
                for i, j in product(range(2), range(6))
                if 4004 * i + 1001 * j <= cash
            ]
            for request in (np.array([2, 2]), np.array([2.1, 1.9])):
                expected = min(legal, key=lambda a: np.sum((request - a) ** 2))
                for risk in (None, DrawdownCBF()):
                    with self.subTest(cents=cents, target=request, risk=risk):
                        np.testing.assert_array_equal(nearest(p, request, risk), expected)

    def test_cash_and_barrier_bind_together(self):
        # Each share costs 1,001. The first loses 40.04 in forecast wealth
        # including the fee, the second breaks even. At cash 2,002 the
        # allowable loss is exactly 40.04. The closest cash-only order [2,0]
        # and closest risk-only order [1,2] each violate the other constraint.
        risk = DrawdownCBF()
        for cash, expected in ((2001.99, [0, 1]), (2002.00, [1, 1]), (2002.01, [1, 1])):
            with self.subTest(cash=cash):
                p = account(cash, [1000, 1000], [-0.03904, 0.001])
                action, status = risk.project(p, [4, 2])
                self.assertEqual(status, "projected")
                np.testing.assert_array_equal(action, expected)
                self.assertTrue(p.feasible(action))
                self.assertGreaterEqual(risk.margin(p, action), -1e-12)
