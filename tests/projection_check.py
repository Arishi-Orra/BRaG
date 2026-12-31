"""Independent Eq. 16 oracle for integer requests using SciPy/HiGHS.

A single MILP feasibility test asks whether ANY strictly better safe order
exists. It uses neither the production one-limit reductions nor SCIP.
"""

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp

from brag.portfolio import FEE, HMAX


def verify_projection(
    prices, lower, live, cash, shares, peak, raw, fill, infeasible, maximum=0.20, alpha=0.10
):
    lo = -np.minimum(shares, HMAX) * live
    hi = HMAX * live.astype(int)
    floor = (1 - alpha) * (cash + prices @ shares) + alpha * (1 - maximum) * peak
    if np.any((fill < lo) | (fill > hi)) or np.any(fill != fill.round()):
        raise AssertionError("Fill outside the share bounds")

    def budgets(a):
        balance = cash - prices @ (a + FEE * abs(a))
        predicted = balance + (prices * (1 + lower)) @ (shares + a)
        return np.array([balance, predicted - floor])

    limits = budgets(fill)
    if limits[0] < -1e-8 or (limits[1] < -1e-12 * peak) != infeasible:
        raise AssertionError("Recorded outcome violates its stated constraints")

    if not infeasible:
        # The integer objective improves by at least one. Each coordinate
        # must leave room for the least possible cost of the other coordinates.
        cutoff = int(np.sum((fill - raw) ** 2)) - 1
        closest = (np.clip(raw, lo, hi) - raw) ** 2
        extra = cutoff - closest.sum()
        if extra < 0:
            return
        radius = np.sqrt(extra + closest).astype(int)
        lo = np.maximum(lo, raw - radius)
        hi = np.minimum(hi, raw + radius)

    # One binary per possible unit increment from lo. For the same asset
    # all three marginal coefficients are nondecreasing, so compacting any
    # subset to its prefix preserves feasibility. All fills have such a prefix.
    sizes = hi - lo
    ids = np.repeat(np.arange(len(lo)), sizes)
    origin = lo[ids] + np.arange(len(ids)) - (np.cumsum(sizes) - sizes)[ids]
    unit_fee = FEE * np.where(origin >= 0, 1, -1)
    rows = [prices[ids] * (1 + unit_fee), prices[ids] * (unit_fee - lower[ids])]
    rhs = budgets(lo) + [1e-8, 1e-12 * peak]
    if not infeasible:
        rows.append(2 * (origin - raw[ids]) + 1)
        rhs = np.r_[rhs, cutoff - np.sum((lo - raw) ** 2)]
    if not len(ids):
        if np.all(rhs >= 0):
            raise AssertionError("A better safe order exists")
        return
    result = milp(
        np.zeros(len(ids)),
        integrality=1,
        bounds=Bounds(0, 1),
        constraints=LinearConstraint(np.array(rows), -np.inf, rhs),
        options={"mip_rel_gap": 0.0},
    )
    if result.status == 0:
        better = lo + np.bincount(ids[result.x > 0.5], minlength=len(lo))
        raise AssertionError(f"Found a better safe order {better} with slack {budgets(better)}")
    if result.status != 2:
        raise RuntimeError(result.message)
