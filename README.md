# OPTIMIZATION-MODEL

*COMPANY* : CODTECH IT SOLUTIONS

*NAME* : SAI PRANAV BHOGARAJU

*INTERN ID* : CTIS7339

*DOMAIN* : DATA SCIENCE

*DURATION* : 6 WEEKS

*MENTOR* : NEELA SANTOSH

## Task 4 — Optimization Model
## Supply Chain Warehouse Allocation — Linear Programming with PuLP
**CodTech IT Solutions | Data Science Internship**

---

## Overview

Solve two realistic business optimization problems using **Linear Programming (LP)** with the **PuLP** library:

**Problem 1 — Transportation LP**: A retailer operates 5 warehouses and must supply 8 stores across India. With 40 possible shipping routes, each with different costs and warehouse capacity constraints, find the allocation that **minimises total shipping cost** while meeting every store's full demand.

**Problem 2 — Production Mix LP**: A warehouse manufactures 4 products using limited labour, machine hours, and raw material. Find the weekly production quantities that **maximise total profit** subject to resource constraints and demand caps.

A sensitivity analysis then shows how the optimal solution changes as warehouse capacities are scaled, giving business insight beyond the single-point solution.

---

## Problems Modelled

### Problem 1: Transportation LP

```
Decision Variables:
  x[w, s] = units shipped from warehouse w to store s   (≥ 0, continuous)

Objective:
  Minimise  Σ_w Σ_s  cost[w,s] × x[w,s]

Constraints:
  ∀ warehouse w :  Σ_s x[w,s] ≤ capacity[w]     (supply limit)
  ∀ store     s :  Σ_w x[w,s] = demand[s]        (all demand met)
  x[w,s] ≥ 0                                      (non-negativity)
```

| | Value |
|---|---|
| Warehouses | 5 (North, South, East, West, Central) |
| Stores | 8 (Delhi, Mumbai, Chennai, Kolkata, Bangalore, Hyderabad, Pune, Ahmedabad) |
| Total supply capacity | 5,000 units |
| Total demand | 3,300 units |
| Decision variables | 40 (5 × 8) |
| Cost saving vs naive | ~32% |

### Problem 2: Production Mix LP

```
Decision Variables:
  q[p] = units of product p produced per week   (≥ 0, continuous)

Objective:
  Maximise  Σ_p  profit[p] × q[p]

Constraints:
  Labour   :  Σ labour[p]  × q[p] ≤ 480 hrs/week
  Machine  :  Σ machine[p] × q[p] ≤ 360 hrs/week
  Material :  Σ material[p]× q[p] ≤ 5000 kg/week
  ∀ p      :  q[p] ≤ max_demand[p]
```

---

## How to Run

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Run the optimizer
python supply_chain_optimizer.py
```

All outputs are saved to `./output_t4/` automatically. Runtime: ~10–30 seconds.

> If PuLP is not installed, the script uses pre-solved results to generate all 6 visualisations so you can review the output immediately.

---

## Output Files

| File | Description |
|---|---|
| `00_problem_setup.png` | Cost matrix heatmap + supply vs demand bar chart |
| `01_network_solution.png` | NetworkX graph — optimal routes with flow volumes |
| `02_warehouse_utilisation.png` | Used vs spare capacity per warehouse |
| `03_cost_comparison.png` | LP optimal vs naive cost + top route contributors |
| `04_production_mix.png` | Production plan, profit by product, resource utilisation |
| `05_sensitivity_analysis.png` | How optimal cost changes as each warehouse scales |
| `optimization_insights.json` | Full solution details (cost, allocation, utilisation) |

---

## Key Concepts Demonstrated

- **LP problem formulation** — objective, decision variables, constraints written in textbook notation then directly in PuLP code
- **Transportation problem** — classic operations research problem found in every supply chain
- **Production mix problem** — resource allocation under multiple binding constraints
- **Sensitivity analysis** — understanding which warehouses are most critical to cost efficiency
- **NetworkX visualisation** — graph-based route display showing active vs inactive routes
- **PuLP solver interface** — CBC (Coin-or Branch and Cut), open-source LP/MIP solver

---

## Sensitivity Analysis Insight

The sensitivity plot answers: *"If we invest in expanding one warehouse's capacity, which gives the best cost reduction?"*

Warehouses with steep slopes on the sensitivity curve are **bottlenecks** — small capacity increases there yield large cost reductions. Flat slopes indicate the warehouse has spare capacity already and expanding it won't help.

---

## Requirements

```
pulp>=2.7.0         # LP modelling + CBC solver (bundled)
networkx>=3.0.0     # Route network visualisation
matplotlib>=3.7.0
seaborn>=0.12.0
pandas>=2.0.0
numpy>=1.24.0
```

---

## References

- Dantzig, G. B. (1947). *Maximization of a linear function of variables subject to linear inequalities.* (Simplex Method)
- Hitchcock, F. L. (1941). *The distribution of a product from several sources to numerous localities.* Journal of Mathematics and Physics.
- Mitchell, S. et al. PuLP: A Linear Programming Toolkit for Python. https://coin-or.github.io/pulp/
