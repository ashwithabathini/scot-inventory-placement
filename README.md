# SCOT Inventory Placement — Tiny Rebuild Inspired by Amazon SCOT

**Inspiration:** Amazon Science, *"The evolution of Amazon's inventory planning system"* (2021) — Deepak Bhatia, Salal Humair, Alp Muharremoglu, Jeff Maurer, Yan Xia and the Supply Chain Optimization Technologies (SCOT) team. https://www.amazon.science/latest-news/the-evolution-of-amazons-inventory-planning-system

## What Amazon published

SCOT rebuilt Amazon's supply chain as a **multi-echelon** system: forecasting, buying and placement unified in a multi-product, multi-fulfillment-center, capacity-constrained optimization under stochastic demand and differentiated delivery speeds, solved with a **Lagrangian decomposition** that computes opportunity costs for storage and flows at every facility and uses them to set inventory positions at every layer of the network.

## What this tiny version does

The same core idea at small scale, on **real M5 data** (Walmart item × store weekly unit sales; extract in `data/`: top 200 items × 10 stores, last 156 weeks):

- **Forecast:** per item × store Normal(μ, σ) from 52 training weeks.
- **Placement:** each item gets an inventory budget (0.9×–1.5× mean weekly demand). Three policies allocate it across the 10 stores: equal split, proportional-to-mean-demand, and **optimized** — greedy marginal-benefit allocation (next unit to the store where `shortage_cost·P(D > stock) − holding_cost` is highest), subject to a per-store capacity cap (130% of store mean demand, shared across items). The marginal benefit of the last unit placed is the discrete analogue of SCOT's Lagrangian opportunity cost.
- **Multi-echelon pooling:** unmet demand can be cross-filled from leftover stock **within the same state** (CA/TX/WI regional echelon) at a transport-cost proxy; national pooling is not allowed, so placement still matters.
- **Backtest:** policies evaluated on the final 52 weeks of real demand, weekly replenishment reset. Demand is real; inventory, holding/shortage/transport costs are **simulated proxies** (holding 0.06–0.12 by state, shortage 1.0, cross-fill 0.3 per unit).

## Verified results (`results/summary.json`, 52-week backtest, ~5.25M demand units)

| Budget | Policy | Fill rate | Local fill | Cost / demand unit |
|---|---|---|---|---|
| 1.00× | equal | 75.1% | 67.4% | 0.291 |
| 1.00× | proportional | 79.6% | 74.5% | 0.234 |
| 1.00× | **optimized** | 79.6% | 74.6% | **0.234** |
| 1.25× | equal | 84.6% | 76.2% | 0.211 |
| 1.25× | proportional | 88.9% | 83.4% | 0.156 |
| 1.25× | **optimized** | **89.1%** | **83.8%** | **0.153** |
| 1.50× | equal | 90.7% | 82.5% | 0.166 |
| 1.50× | proportional | 93.6% | 88.8% | 0.124 |
| 1.50× | **optimized** | **93.8%** | **89.3%** | **0.121** |

Honest read:

- **Placement matters a lot vs naive equal split:** optimized cuts cost per demand unit ~20% at 1.0× budget and ~27% at 1.25–1.5×, with +4.5pp fill rate at 1.0×.
- **Optimized only edges out proportional-to-mean** (−1.6% cost at 1.25×, −2.9% at 1.5×; a tie at ≤1.0×). When σ scales with μ, proportional allocation is already near the marginal-benefit optimum; the optimizer earns its keep at higher service levels, where it shifts safety stock toward high-variance stores and cheaper-holding states, and when capacity binds.
- Regional pooling is worth ~5pp of fill rate over local-only at 1.25× (89.1% vs 83.8%) — the multi-echelon effect SCOT describes, in miniature.

## Limitations

- Normal demand approximation; no lead times, no replenishment dynamics (weekly reset), no perishability, no price/markdown decisions.
- Cost figures are unitless proxies, not dollars; store "regions" are M5 states, not a real fulfillment network.
- Forecast is a simple μ/σ estimate, not SCOT-scale ML forecasting; placement quality is bounded by it.

## Run it

```bash
pip install -r requirements.txt
python run_placement.py    # writes results/summary.json, CSV, chart (~35s)
python -m pytest -q        # 6 tests
```
