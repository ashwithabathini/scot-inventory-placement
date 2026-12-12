"""SCOT-inspired placement backtest on real M5 weekly demand.

Data: data/m5_weekly_extract.csv.gz — top 200 items x 10 stores, last 156
weeks of M5 (real Walmart unit sales). Forecast mu/sigma per item x store
from weeks 53-104; backtest allocation policies on the final 52 weeks.
Weekly replenishment reset; cross-store fill = pooling proxy. Simulation
labels: demand is real, inventory/costs are simulated proxies.
"""
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from scot_placement import (allocate_equal, allocate_marginal,
                            allocate_proportional, simulate)

ROOT = Path(__file__).parent
RESULTS = ROOT / "results"
BUDGET_FACTORS = [0.9, 1.0, 1.1, 1.25, 1.5]
# Holding-cost proxy by state (relative warehousing cost), shortage cost = 1.
HOLDING_BY_STATE = {"CA": 0.12, "TX": 0.08, "WI": 0.06}


def main() -> None:
    RESULTS.mkdir(exist_ok=True)
    df = pd.read_csv(ROOT / "data" / "m5_weekly_extract.csv.gz")
    weeks = sorted(df.wm_yr_wk.unique())
    assert len(weeks) == 156, len(weeks)
    train_weeks, test_weeks = weeks[52:104], weeks[104:]
    stores = sorted(df.store_id.unique())
    state_of = df.drop_duplicates("store_id").set_index("store_id").state_id
    holding = np.array([HOLDING_BY_STATE[state_of[s]] for s in stores])
    state_codes = {s: i for i, s in enumerate(sorted(set(state_of[stores])))}
    groups = np.array([state_codes[state_of[s]] for s in stores])  # regional pooling

    pivot = df.pivot_table(index=["item_id", "store_id"], columns="wm_yr_wk",
                           values="units", aggfunc="sum").fillna(0)
    items = sorted(df.item_id.unique())

    # Per-store capacity: 130% of that store's mean weekly demand across items.
    store_mean = np.array([pivot.xs(s, level="store_id")[train_weeks].values.mean(axis=1).sum()
                           for s in stores])
    capacity_total = 1.3 * store_mean

    rows = []
    for factor in BUDGET_FACTORS:
        agg = {p: [] for p in ("equal", "proportional", "optimized")}
        # capacity is shared across items; track remaining for optimized policy
        remaining_cap = capacity_total * factor
        for item in items:
            sub = pivot.xs(item, level="item_id").reindex(stores)
            mu = sub[train_weeks].values.mean(axis=1)
            sigma = sub[train_weeks].values.std(axis=1)
            demand = sub[test_weeks].values.T  # [weeks, stores]
            budget = factor * mu.sum()
            allocs = {
                "equal": allocate_equal(mu, budget),
                "proportional": allocate_proportional(mu, budget),
                "optimized": allocate_marginal(mu, sigma, budget, remaining_cap, holding),
            }
            remaining_cap = remaining_cap - allocs["optimized"]
            for policy, alloc in allocs.items():
                agg[policy].append(simulate(demand, alloc, holding, groups=groups))
        for policy, parts in agg.items():
            demand_units = sum(p["demand_units"] for p in parts)
            filled = sum(p["fill_rate"] * p["demand_units"] for p in parts)
            rows.append({
                "budget_factor": factor,
                "policy": policy,
                "demand_units": demand_units,
                "fill_rate": filled / demand_units,
                "local_fill_rate": sum(p["local_fill_rate"] * p["demand_units"] for p in parts) / demand_units,
                "stockout_units": sum(p["stockout_units"] for p in parts),
                "cross_filled_units": sum(p["cross_filled_units"] for p in parts),
                "total_cost": sum(p["total_cost"] for p in parts),
                "cost_per_demand_unit": sum(p["total_cost"] for p in parts) / demand_units,
            })

    summary = {
        "dataset": "M5 (Walmart) top-200 items x 10 stores, weekly units; "
                   "forecast from 52 training weeks, backtest final 52 weeks",
        "items": len(items), "stores": stores,
        "train_weeks": [str(train_weeks[0]), str(train_weeks[-1])],
        "test_weeks": [str(test_weeks[0]), str(test_weeks[-1])],
        "holding_cost_by_state": HOLDING_BY_STATE,
        "shortage_cost": 1.0, "cross_fill_cost": 0.3,
        "capacity_rule": "per-store cap = 130% of store mean weekly demand (x budget factor), shared across items for optimized policy",
        "results": rows,
    }
    (RESULTS / "summary.json").write_text(json.dumps(summary, indent=2))
    with open(RESULTS / "placement_results.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for policy in ("equal", "proportional", "optimized"):
        pts = [r for r in rows if r["policy"] == policy]
        axes[0].plot([r["budget_factor"] for r in pts], [r["fill_rate"] for r in pts],
                     marker="o", label=policy)
        axes[1].plot([r["budget_factor"] for r in pts],
                     [r["cost_per_demand_unit"] for r in pts], marker="o", label=policy)
    axes[0].set_xlabel("Inventory budget (x mean weekly demand)")
    axes[0].set_ylabel("Fill rate (52-week backtest)")
    axes[0].set_title("Service level by placement policy"); axes[0].legend()
    axes[1].set_xlabel("Inventory budget (x mean weekly demand)")
    axes[1].set_ylabel("Cost per demand unit (proxy)")
    axes[1].set_title("Holding + stockout + cross-fill cost"); axes[1].legend()
    fig.tight_layout(); fig.savefig(RESULTS / "placement_tradeoff.png", dpi=150)

    for r in rows:
        print(f"budget={r['budget_factor']:.2f} {r['policy']:>12} "
              f"fill={r['fill_rate']:.4f} local={r['local_fill_rate']:.4f} cost/unit={r['cost_per_demand_unit']:.4f} "
              f"stockouts={r['stockout_units']:.0f}")


if __name__ == "__main__":
    main()
