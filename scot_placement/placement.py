"""Placement policies + backtest simulation.

Demand per item x store is forecast as Normal(mu, sigma) from the training
year. The optimized policy allocates each item's inventory budget across
stores by marginal benefit: the next unit goes to the store where it most
reduces expected shortage cost net of holding cost,

    benefit(store, s) = shortage_cost * P(D > s) - holding_cost[store]

subject to per-store capacity. This is the discrete analogue of SCOT's
Lagrangian idea: a single shadow price (the marginal benefit of the last
unit placed) balances inventory positions across the network.
"""
import numpy as np
from scipy.stats import norm


def allocate_equal(mu: np.ndarray, budget: float) -> np.ndarray:
    return np.full(len(mu), budget / len(mu))


def allocate_proportional(mu: np.ndarray, budget: float) -> np.ndarray:
    return budget * mu / mu.sum() if mu.sum() > 0 else allocate_equal(mu, budget)


def allocate_marginal(mu, sigma, budget, capacity, holding_cost,
                      shortage_cost=1.0):
    """Greedy marginal-benefit allocation for one item across stores.

    mu, sigma, capacity, holding_cost: per-store arrays. budget: total units.
    Returns integer allocation summing to <= budget, respecting capacity.
    """
    mu = np.asarray(mu, float); sigma = np.maximum(np.asarray(sigma, float), 1e-6)
    capacity = np.asarray(capacity, float); holding_cost = np.asarray(holding_cost, float)
    alloc = np.zeros(len(mu))
    for _ in range(int(round(budget))):
        benefit = shortage_cost * (1 - norm.cdf((alloc - mu) / sigma)) - holding_cost
        benefit = np.where(alloc >= capacity, -np.inf, benefit)
        j = int(np.argmax(benefit))
        if not np.isfinite(benefit[j]):
            break
        alloc[j] += 1
    return alloc


def simulate(demand: np.ndarray, alloc: np.ndarray, holding_cost: np.ndarray,
             shortage_cost=1.0, cross_fill_cost=0.3, groups=None):
    """Backtest one item: demand [weeks, stores], alloc [stores] reset weekly.

    Unmet demand at a store can be cross-filled from another store's leftover
    at cross_fill_cost per unit (multi-echelon pooling proxy), if that is
    cheaper than a stockout. Returns aggregate metrics (simulation).
    """
    demand = np.asarray(demand, float); alloc = np.asarray(alloc, float)
    filled_local = np.minimum(demand, alloc)
    leftover = alloc - filled_local
    unmet = demand - filled_local
    # Cross-fill only within a region (group): inventory pooled at the
    # regional echelon, not nationally — placement still matters.
    if groups is None:
        groups = np.zeros(demand.shape[1], dtype=int)
    groups = np.asarray(groups)
    cross = np.zeros(len(demand)); pool = np.zeros(len(demand))
    if cross_fill_cost < shortage_cost:
        for g in np.unique(groups):
            idx = groups == g
            pool += leftover[:, idx].sum(axis=1)
            cross += np.minimum(unmet[:, idx].sum(axis=1), leftover[:, idx].sum(axis=1))
    filled = filled_local.sum(axis=1) + cross
    stockout = demand.sum(axis=1) - filled
    held = pool - cross
    cost = (held * holding_cost.mean() + stockout * shortage_cost
            + cross * cross_fill_cost)
    return {
        "demand_units": float(demand.sum()),
        "fill_rate": float(filled.sum() / demand.sum()) if demand.sum() else 1.0,
        "local_fill_rate": float(filled_local.sum() / demand.sum()) if demand.sum() else 1.0,
        "stockout_units": float(stockout.sum()),
        "cross_filled_units": float(cross.sum()),
        "avg_leftover_units": float(held.mean()),
        "total_cost": float(cost.sum()),
        "cost_per_demand_unit": float(cost.sum() / demand.sum()) if demand.sum() else 0.0,
    }
