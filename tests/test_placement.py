import numpy as np

from scot_placement import (allocate_equal, allocate_marginal,
                            allocate_proportional, simulate)

MU = np.array([100.0, 10.0, 10.0])
SIGMA = np.array([10.0, 10.0, 10.0])
HOLD = np.array([0.1, 0.1, 0.1])
CAP = np.array([1000.0, 1000.0, 1000.0])


def test_allocations_sum_to_budget():
    assert allocate_equal(MU, 120).sum() == 120
    assert abs(allocate_proportional(MU, 120).sum() - 120) < 1e-9
    assert allocate_marginal(MU, SIGMA, 120, CAP, HOLD).sum() == 120


def test_marginal_respects_capacity():
    cap = np.array([50.0, 1000.0, 1000.0])
    alloc = allocate_marginal(MU, SIGMA, 120, cap, HOLD)
    assert alloc[0] <= 50


def test_marginal_favors_high_demand_store_over_equal():
    alloc = allocate_marginal(MU, SIGMA, 120, CAP, HOLD)
    assert alloc[0] > allocate_equal(MU, 120)[0]


def test_simulate_perfect_fill_when_stock_covers_demand():
    demand = np.array([[5.0, 5.0], [3.0, 7.0]])
    out = simulate(demand, np.array([10.0, 10.0]), np.array([0.1, 0.1]))
    assert out["fill_rate"] == 1.0 and out["stockout_units"] == 0


def test_cross_fill_pools_leftover():
    demand = np.array([[20.0, 0.0]])  # store A short, store B has leftover
    out = simulate(demand, np.array([10.0, 10.0]), np.array([0.1, 0.1]))
    assert out["fill_rate"] == 1.0 and out["cross_filled_units"] == 10.0


def test_optimized_beats_equal_on_skewed_demand():
    rng = np.random.default_rng(7)
    demand = np.maximum(rng.normal(MU, SIGMA, size=(52, 3)), 0)
    groups = np.array([0, 1, 2])  # no cross-fill: placement matters
    opt = simulate(demand, allocate_marginal(MU, SIGMA, 120, CAP, HOLD), HOLD, groups=groups)
    eq = simulate(demand, allocate_equal(MU, 120), HOLD, groups=groups)
    assert opt["fill_rate"] > eq["fill_rate"]
    assert opt["total_cost"] < eq["total_cost"]
