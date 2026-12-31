"""Exact fallback for a slow binary subproblem in integer projection."""

import numpy as np


def integer_cover(cost: np.ndarray, gain: np.ndarray, need: float) -> np.ndarray:
    """Minimize integer cost subject to a single lower bound on total gain.

    At each attainable cost keep the largest gain so far. A feasible prefix
    bounds the cost axis. One bit per item and cost permits backtracking
    without retaining the entire floating-point table.
    """
    weights = cost.astype(np.int64)
    if not np.array_equal(cost, weights) or np.any(weights <= 0) or np.any(gain <= 0):
        raise ValueError("The dynamic program requires positive integer costs and positive gains")
    pivot = int(np.searchsorted(gain.cumsum(), need))
    if pivot >= len(cost):
        raise ValueError("No subset covers the required amount")
    budget = int(weights[: pivot + 1].sum())
    if (budget + 1) * len(weights) > 8_000_000_000:
        raise MemoryError("Residual cover exceeds the 1 GB backtracking budget")

    take = np.zeros((len(weights), (budget + 8) // 8), dtype=np.uint8)
    best = np.full(budget + 1, -np.inf)
    best[0] = 0
    reachable = 0
    for i, weight in enumerate(weights):
        reachable = min(budget, reachable + weight)
        if weight > reachable:
            continue
        # Form the candidate before mutating best so each item is used at most once.
        candidate = best[: reachable - weight + 1] + gain[i]
        previous = best[weight : reachable + 1]
        bits = np.packbits(candidate > previous, bitorder="little")
        take[i, : len(bits)] = bits
        np.maximum(previous, candidate, out=previous)

    optimum = int(np.flatnonzero(best >= need)[0])
    remaining = optimum
    chosen = np.zeros(len(weights), dtype=bool)
    for i in range(len(weights) - 1, -1, -1):
        before = remaining - weights[i]
        if before >= 0 and int(take[i, before // 8]) & (1 << (before % 8)):
            chosen[i] = True
            remaining = before
    if remaining or gain[chosen].sum() < need - 1e-8:
        raise ArithmeticError("Residual projection failed verification")
    return chosen
