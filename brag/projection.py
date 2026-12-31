"""Equations 10–16. All constraints apply to the actual integer order."""

from dataclasses import dataclass

import numpy as np
from pyscipopt import Model, quicksum

from brag.cover import integer_cover
from brag.portfolio import CASH_TOL

BARRIER_TOL = 1e-12  # Dimensionless margin relative to the running peak.


@dataclass(frozen=True)
class DrawdownCBF:
    """Enforce predicted drawdown decay on the actual integer portfolio.

    A nonnegative margin is a forecast check. Realized drawdowns are
    measured separately at the next observed close.
    """

    maximum: float = 0.20
    alpha: float = 0.10

    def __post_init__(self):
        if not 0 < self.maximum < 1 or self.alpha <= 0:
            raise ValueError("Invalid barrier parameters")

    def barrier(self, value, peak):
        return self.maximum - (1 - value / peak)

    def predict(self, p, a):
        forecast = p.prices * (1 + p.lower)
        return float(p.cash_after(a) + forecast @ (p.shares + a))

    def floor(self, p):
        # Equivalent to B(V_next) >= (1-alpha) B(V_t), with today's peak.
        return (1 - self.alpha) * p.value + self.alpha * (1 - self.maximum) * p.peak

    def margin(self, p, a):
        # A new predicted peak has zero drawdown (Eqs. 10 and 11).
        predicted = self.predict(p, a)
        return (min(predicted, p.peak) - self.floor(p)) / p.peak

    def project(self, p, proposed):
        """Eq. 16 is centered at the raw policy request, even if unaffordable."""
        proposed = np.asarray(proposed)
        if p.feasible(proposed) and self.margin(p, proposed) >= -BARRIER_TOL:
            return proposed.copy(), "accepted"
        action = nearest(p, proposed, self)
        if action is None:
            # Maximize the attainable barrier margin under physical constraints.
            # This branch is logged and never reported as a safe projection.
            return best_effort(p), "infeasible"
        if not p.feasible(action) or self.margin(p, action) < -BARRIER_TOL:
            raise ArithmeticError("Projection failed independent check")
        return action, "projected"


def _model(p):
    m = Model()
    m.hideOutput()
    m.setRealParam("numerics/feastol", 1e-9)
    lo, hi = p.bounds
    a = [m.addVar(vtype="I", lb=int(low), ub=int(high)) for low, high in zip(lo, hi)]
    z = [m.addVar(lb=0, ub=p.limit) for _ in a]
    for x, y in zip(a, z):
        m.addCons(y >= x)
        m.addCons(y >= -x)
    # z >= |a| is exact here. Increasing z can only hurt feasibility or value.
    cost = quicksum(float(v * p.fee) * y for v, y in zip(p.prices, z))
    spent = quicksum(float(v) * x for v, x in zip(p.prices, a)) + cost
    gain = quicksum(float(v) * x for v, x in zip(p.prices * p.lower, a)) - cost
    # Keep the original economic bounds in the joint model. Relaxing these
    # changes the solver's choice between equal-distance trades.
    m.addCons(spent <= p.cash)
    return m, a, gain


def _solve(m, a, p):
    m.optimize()
    status = str(m.getStatus())
    if status == "infeasible":
        return None
    if status != "optimal":
        raise RuntimeError(f"Integer projection solver stopped with status {status}")
    order = np.rint([m.getVal(x) for x in a]).astype(int)
    if not p.feasible(order):
        raise ArithmeticError("Solver returned an infeasible order")
    return order


def best_effort(p):
    # Coordinate-wise optimum without the budget. If affordable it is globally optimal.
    lo, hi = p.bounds
    a = np.where(p.lower > p.fee, hi, np.where(p.lower < -p.fee, lo, 0))
    if p.feasible(a):
        return a
    model, order, gain = _model(p)
    model.setObjective(gain, "maximize")
    result = _solve(model, order, p)
    if result is None:
        raise RuntimeError("Even holding cash and current inventory is infeasible")
    return result


def _cover(cost, gain, rhs, tolerance):
    """Cover the residual deficit with the same slack as the original constraint."""
    # Depth-first branch on the fractional item. Excluding one prefix
    # item or including one suffix item often attains the LP lower bound.
    size = len(cost)
    required = rhs - tolerance
    if required <= 0:
        return np.zeros(size, dtype=bool)
    cumulative = gain.cumsum()
    if size == 0 or cumulative[-1] < required:
        return None
    pivot = int(np.searchsorted(cumulative, required))
    incumbent = np.arange(size) <= pivot
    best = cost[: pivot + 1].sum()
    integer = np.equal(cost, np.rint(cost)).all()
    # Descendants inherit the slack. Never subtract it again per branch.
    stack = [(np.arange(size), required, 0.0, [])]
    for _ in range(150):
        if not stack:
            return incumbent
        available, need, spent, kept = stack.pop()
        if spent >= best - 1e-9:
            continue
        if need <= 0:
            incumbent[:] = False
            incumbent[kept] = True
            best = spent
            continue
        total = gain[available].cumsum()
        j = int(np.searchsorted(total, need))
        if j >= len(available):
            continue
        i = available[j]
        feasible_cost = spent + cost[available[: j + 1]].sum()
        lower = feasible_cost - cost[i] * (total[j] - need) / gain[i]
        if integer:
            lower = np.ceil(lower - 1e-8)
        if feasible_cost < best:
            best = feasible_cost
            incumbent[:] = False
            incumbent[kept] = True
            incumbent[available[: j + 1]] = True
        if lower >= best - 1e-9:
            continue
        remaining = np.concatenate((available[:j], available[j + 1 :]))
        stack.append((remaining, need - gain[i], spent + cost[i], kept + [i]))
        stack.append((remaining, need, spent, kept))
    # General exact solver for the harder residual covering problems.
    from scipy.optimize import Bounds, LinearConstraint, milp

    def solve(bound):
        # Long stalls can occur even for a single resource. The verified
        # replay used a five-second cutoff for integer residuals only.
        can_retry = integer and (cost > 0).all() and gain.sum() >= bound
        options = {"mip_rel_gap": 0.0}
        if can_retry:
            options["time_limit"] = 5.0
        res = milp(
            cost,
            integrality=1,
            bounds=Bounds(0, 1),
            constraints=LinearConstraint(gain[None, :], bound, np.inf),
            options=options,
        )
        if res.status == 1 and can_retry:
            return integer_cover(cost, gain, bound)
        if not res.success and res.status != 2:
            raise RuntimeError(f"Residual projection failed: {res.message}")
        return res.x > 0.5 if res.success else None

    # Prefer the nominal solve on ties. Perturbing the MILP right-hand side
    # can change which equally close order is selected and hence later holdings.
    nominal = solve(rhs)
    if integer and nominal is not None:
        fractional = (cumulative[pivot] - required) / gain[pivot]
        lower = cost[: pivot + 1].sum() - cost[pivot] * fractional
        if cost[nominal].sum() <= np.ceil(lower - 1e-8):
            return nominal
    relaxed = solve(required)
    if relaxed is None or nominal is None or cost[relaxed].sum() < cost[nominal].sum():
        return relaxed
    return nominal


def _one_limit(p, target, base, cbf):
    """Exact one-resource relaxation via marginal one-share moves.

    Every asset's marginal cost increases and marginal benefit decreases.
    A prefix of moves is therefore optimal within each asset. Solve the
    fractional knapsack, fix variables by the dual gap and solve the small
    residual 0/1 problem if needed. The caller checks the other constraint.
    """
    lo, hi = p.bounds
    # Apply the execution tolerance once, in currency units, before *any*
    # pivot, bound or residual search. A strict comparison can otherwise
    # reject an exact 1,001 saving represented as 1000.9999999999999.
    if cbf is None:
        deficit = -p.cash_after(base)
        tolerance = CASH_TOL
        end = lo
    else:
        deficit = cbf.floor(p) - cbf.predict(p, base)
        tolerance = BARRIER_TOL * p.peak
        end = np.where(p.lower > p.fee, hi, np.where(p.lower < -p.fee, lo, 0))
    if deficit <= tolerance:
        return base
    # If base is already on the optimum side, there is no improving move.
    size = np.abs(end - base)
    ids = np.repeat(np.arange(len(base)), size)
    if not len(ids):
        return None
    start = np.cumsum(size) - size
    offset = np.arange(len(ids)) - start[ids]
    direction = np.sign(end - base)[ids]
    prev = base[ids] + offset * direction
    marginal_fee = p.fee * (np.abs(prev + direction) - np.abs(prev))
    gain = p.prices[ids] * (
        (-direction if cbf is None else p.lower[ids] * direction) - marginal_fee
    )
    cost = np.maximum(0.0, 1 + 2 * direction * (prev - target[ids]))
    valid = gain > 0
    order = np.where(valid)[0][np.argsort(cost[valid] / gain[valid], kind="stable")]
    gain, cost = gain[order], cost[order]
    # Summing many positive moves can lose more than the cash tolerance
    # when unwinding a large request. Allow one rounding unit per addition
    # in the relaxation only. Execution still uses the original limits.
    tolerance += len(gain) * np.spacing(deficit)
    need = deficit - tolerance
    if need <= 0:
        return None
    cumulative = np.cumsum(gain)
    pivot = int(np.searchsorted(cumulative, need))
    if pivot == len(order):
        return None
    price = cost[pivot] / gain[pivot]
    gap = price * (cumulative[pivot] - need)
    reduced = cost - price * gain
    chosen = np.arange(len(order)) <= pivot
    # Any point improving on the rounded LP pays at most 'gap' in reduced costs.
    free = np.flatnonzero(np.abs(reduced) <= gap + 1e-7)
    if gap > 1e-8 and len(free) > 1:
        fixed = chosen.copy()
        fixed[free] = False
        rhs = deficit - gain[fixed].sum()
        solution = _cover(cost[free], gain[free], rhs, tolerance)
        if solution is None:
            return None
        chosen[free] = solution
    # Prefix-compact any tied moves. This cannot increase cost or reduce benefit.
    counts = np.bincount(ids[order[chosen]], minlength=len(base))
    return base + counts * np.sign(end - base)


def nearest(p, target, cbf=None):
    """Nearest share vector under portfolio constraints and optional CBF."""
    target = np.asarray(target, dtype=float)
    if target.shape != p.prices.shape or not np.isfinite(target).all():
        raise ValueError("Invalid order target")
    rounded = np.clip(np.rint(target), *p.bounds).astype(int)
    if p.feasible(rounded) and (cbf is None or cbf.margin(p, rounded) >= -BARRIER_TOL):
        return rounded
    if cbf is not None and cbf.floor(p) - p.peak > BARRIER_TOL * p.peak:
        return None
    for constraint in [cbf, None] if cbf else [None]:
        candidate = _one_limit(p, target, rounded, constraint)
        if candidate is None or not p.feasible(candidate):
            continue
        margin = cbf.margin(p, candidate) if cbf is not None else np.inf
        if margin < -BARRIER_TOL:
            continue
        # At equality, verify optimality with the full integer model below.
        # Feasibility alone cannot detect an extra one-share adjustment.
        if p.cash_after(candidate) <= CASH_TOL or margin <= BARRIER_TOL:
            break
        return candidate
    if cbf is not None:
        optimum = best_effort(p)
        if cbf.margin(p, optimum) < -BARRIER_TOL:
            return None
    m, a, gain = _model(p)
    if cbf is not None:
        deficit = cbf.floor(p) - cbf.predict(p, np.zeros_like(rounded))
        m.addCons(gain >= deficit)
    # Separable epigraph of the squared Euclidean objective.
    deviations = []
    for x, v in zip(a, target):
        y = m.addVar(lb=0)
        m.addCons(y >= (x - float(v)) ** 2)
        deviations.append(y)
    m.setObjective(quicksum(deviations), "minimize")
    result = _solve(m, a, p)
    if result is None:
        raise RuntimeError("A feasible point existed but the nearest-order solve failed")
    if cbf is not None and cbf.margin(p, result) < -BARRIER_TOL:
        raise ArithmeticError("Integer solver returned a barrier violation")
    return result
