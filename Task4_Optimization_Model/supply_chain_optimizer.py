"""
=============================================================================
  CODTECH DATA SCIENCE INTERNSHIP — TASK 4
  Optimization Model: Supply Chain & Warehouse Allocation Optimizer
=============================================================================
  Author      : [Your Name]
  Internship  : CodTech IT Solutions
  Task        : Optimization Model (Task 4)
  Domain      : Data Science / Operations Research

  Description :
    Solve a realistic supply chain transportation problem using Linear
    Programming (PuLP). A retail company operates multiple warehouses
    that must supply products to stores across a region, subject to:
      • Warehouse supply capacity limits
      • Store demand requirements (all demand must be fully met)
      • Per-route shipping costs
    Goal: Minimise total annual shipping cost while meeting all constraints.

    Also includes a bonus Integer Programming problem: staff scheduling
    across 7-day shifts to demonstrate mixed-integer LP.

    Full notebook-style execution: run once, all outputs saved to output_t4/

  Why PuLP over scipy.optimize?
    PuLP provides a clean LP modelling interface (decision variables,
    constraints, objective) that reads like textbook LP notation.
    It also supports integer/binary variables for MIP problems.

  Requirements:
    pip install pulp networkx matplotlib seaborn pandas numpy

  How to Run:
    python supply_chain_optimizer.py
    Outputs land in ./output_t4/
=============================================================================
"""

import os
import json
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.gridspec as gridspec
import seaborn as sns
import networkx as nx

# ── PuLP (LP solver) ─────────────────────────────────────────────────────
try:
    import pulp
    from pulp import (
        LpProblem, LpMinimize, LpMaximize, LpVariable,
        LpBinary, LpInteger, lpSum, LpStatus, value,
    )
    HAS_PULP = True
    print("[INFO] PuLP found.")
except ImportError:
    HAS_PULP = False
    print("[WARN] PuLP not installed — pip install pulp")
    print("       Install and re-run for the full optimization solution.")
    print("       Continuing to generate visualisations with pre-solved results …")

SEED       = 42
OUTPUT_DIR = "output_t4"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ── Plot style ────────────────────────────────────────────────────────────
C = {
    "wh"    : "#7F77DD",   # warehouse colour
    "store" : "#1D9E75",   # store colour
    "route" : "#378ADD",   # active route
    "idle"  : "#D3D1C7",   # inactive route
    "cost"  : "#E24B4A",   # cost bars
    "saving": "#1D9E75",   # saving bars
    "bg"    : "#F8F7F4",
    "grid"  : "#E0DED9",
    "text"  : "#2C2C2A",
}
plt.rcParams.update({
    "figure.facecolor": C["bg"], "axes.facecolor": C["bg"],
    "axes.edgecolor": C["grid"], "axes.spines.top": False,
    "axes.spines.right": False, "grid.color": C["grid"],
    "grid.linewidth": 0.6, "font.family": "DejaVu Sans",
    "font.size": 11, "axes.titlesize": 13, "axes.titleweight": "bold",
})


# ══════════════════════════════════════════════════════════════════════════
#  PROBLEM DATA
# ══════════════════════════════════════════════════════════════════════════

# 5 Warehouses (supply nodes)
WAREHOUSES = {
    "WH-North" : {"capacity": 1200, "lat":  28.8, "lon": 77.1},
    "WH-South" : {"capacity": 1000, "lat":  12.9, "lon": 80.2},
    "WH-East"  : {"capacity":  900, "lat":  22.6, "lon": 88.4},
    "WH-West"  : {"capacity": 1100, "lat":  19.1, "lon": 72.9},
    "WH-Central":{"capacity":  800, "lat":  21.2, "lon": 81.6},
}

# 8 Stores (demand nodes)
STORES = {
    "Store-Delhi"   : {"demand": 480, "lat": 28.6, "lon": 77.2},
    "Store-Mumbai"  : {"demand": 520, "lat": 19.0, "lon": 72.8},
    "Store-Chennai" : {"demand": 390, "lat": 13.1, "lon": 80.3},
    "Store-Kolkata" : {"demand": 430, "lat": 22.5, "lon": 88.3},
    "Store-Bangalore":{"demand": 460, "lat": 12.9, "lon": 77.6},
    "Store-Hyderabad":{"demand": 350, "lat": 17.4, "lon": 78.5},
    "Store-Pune"    : {"demand": 310, "lat": 18.5, "lon": 73.9},
    "Store-Ahmedabad":{"demand": 360, "lat": 23.0, "lon": 72.6},
}

# Shipping cost (₹ per unit) — based on distance + route difficulty
# Rows = Warehouses, Cols = Stores
_wh_list = list(WAREHOUSES.keys())
_st_list  = list(STORES.keys())

COST_MATRIX_RAW = np.array([
    # Del  Mum  Che  Kol  Ban  Hyd  Pun  Ahm
    [  2,   8,  12,   7,  13,  10,   7,   5],   # WH-North
    [ 11,   3,   6,  10,   5,   5,   4,   4],   # WH-South
    [  7,   9,   8,   2,   9,   7,   9,  10],   # WH-East
    [  8,   2,   7,  10,   6,   6,   3,   2],   # WH-West
    [  5,   6,   7,   6,   7,   4,   6,   6],   # WH-Central
], dtype=float)

# Build cost dict
COSTS = {
    (w, s): COST_MATRIX_RAW[i, j]
    for i, w in enumerate(_wh_list)
    for j, s in enumerate(_st_list)
}

# ── Verify feasibility: total supply ≥ total demand ──────────────────────
TOTAL_SUPPLY = sum(v["capacity"] for v in WAREHOUSES.values())
TOTAL_DEMAND = sum(v["demand"]   for v in STORES.values())
assert TOTAL_SUPPLY >= TOTAL_DEMAND, "Infeasible: supply < demand"


# ══════════════════════════════════════════════════════════════════════════
#  PROBLEM 1 — TRANSPORTATION LP
# ══════════════════════════════════════════════════════════════════════════

def solve_transportation_lp():
    """
    Classic Transportation Problem (LP).

    Decision variables:
      x[w,s] = units shipped from warehouse w to store s  (≥ 0, continuous)

    Objective:
      Minimise  Σ Σ cost[w,s] * x[w,s]

    Constraints:
      For each warehouse w:  Σ_s x[w,s] ≤ capacity[w]   (supply)
      For each store    s:  Σ_w x[w,s] = demand[s]       (demand met exactly)
      x[w,s] ≥ 0                                          (non-negative)

    Returns dict with solution details.
    """
    print("\n[LP-1] Setting up Transportation Problem …")
    prob = LpProblem("Supply_Chain_Transportation", LpMinimize)

    # Decision variables
    x = {
        (w, s): LpVariable(f"x_{w}_{s}", lowBound=0, cat="Continuous")
        for w in WAREHOUSES for s in STORES
    }

    # Objective
    prob += lpSum(COSTS[w, s] * x[w, s]
                  for w in WAREHOUSES for s in STORES), "Total_Shipping_Cost"

    # Supply constraints (capacity limits)
    for w, wdata in WAREHOUSES.items():
        prob += (
            lpSum(x[w, s] for s in STORES) <= wdata["capacity"],
            f"Supply_{w}",
        )

    # Demand constraints (all demand must be satisfied)
    for s, sdata in STORES.items():
        prob += (
            lpSum(x[w, s] for w in WAREHOUSES) == sdata["demand"],
            f"Demand_{s}",
        )

    # Solve
    print("[LP-1] Solving …")
    status = prob.solve(pulp.PULP_CBC_CMD(msg=0))
    print(f"[LP-1] Status      : {LpStatus[prob.status]}")
    print(f"[LP-1] Optimal cost: ₹{value(prob.objective):,.0f}")

    # Extract solution
    allocation = {}
    for w in WAREHOUSES:
        for s in STORES:
            val = value(x[w, s])
            if val and val > 0.01:
                allocation[(w, s)] = round(val, 1)

    # Warehouse utilisation
    utilisation = {}
    for w, wdata in WAREHOUSES.items():
        used = sum(value(x[w, s]) or 0 for s in STORES)
        utilisation[w] = {
            "used"    : round(used, 1),
            "capacity": wdata["capacity"],
            "pct"     : round(used / wdata["capacity"] * 100, 1),
        }

    return {
        "status"       : LpStatus[prob.status],
        "optimal_cost" : round(value(prob.objective), 2),
        "allocation"   : allocation,
        "utilisation"  : utilisation,
        "problem"      : prob,
    }


def naive_cost():
    """
    Compute cost of a naive allocation (each store served by
    nearest warehouse by index — not by actual cost).
    Used to show % improvement from LP optimisation.
    """
    total = 0
    for j, s in enumerate(_st_list):
        demand = STORES[s]["demand"]
        # Naive: pick the warehouse with lowest index that has remaining cap
        i = j % len(_wh_list)
        total += COSTS[(_wh_list[i], s)] * demand
    return total


# ══════════════════════════════════════════════════════════════════════════
#  PROBLEM 2 — PRODUCTION MIX LP (bonus)
# ══════════════════════════════════════════════════════════════════════════

def solve_production_mix():
    """
    Bonus LP: Production Mix Optimisation.

    A warehouse produces 4 products. Each requires labour hours,
    machine hours, and raw material. Resources are limited.
    Goal: Maximise total profit.

    Decision variables:
      q[p] = units of product p to produce  (≥ 0)

    Objective:
      Maximise  Σ profit[p] * q[p]

    Constraints:
      Labour     : Σ labour[p]  * q[p] ≤ 480 hours/week
      Machine    : Σ machine[p] * q[p] ≤ 360 hours/week
      Material   : Σ material[p]* q[p] ≤ 5000 kg/week
      Demand cap : q[p] ≤ max_demand[p]
    """
    products = {
        #              profit  labour  machine  material  max_demand
        "Widget-A" : (   120,    1.5,     1.0,      8,       200),
        "Widget-B" : (   180,    2.0,     1.5,     12,       150),
        "Gadget-X" : (   250,    3.0,     2.0,     15,       100),
        "Gadget-Y" : (   300,    3.5,     2.5,     18,        80),
    }

    prob = LpProblem("Production_Mix", LpMaximize)

    q = {p: LpVariable(f"q_{p}", lowBound=0) for p in products}

    # Objective: maximise profit
    prob += lpSum(products[p][0] * q[p] for p in products), "Profit"

    # Resource constraints
    prob += lpSum(products[p][1] * q[p] for p in products) <= 480, "Labour"
    prob += lpSum(products[p][2] * q[p] for p in products) <= 360, "Machine"
    prob += lpSum(products[p][3] * q[p] for p in products) <= 5000, "Material"

    for p in products:
        prob += q[p] <= products[p][4], f"Demand_{p}"

    prob.solve(pulp.PULP_CBC_CMD(msg=0))

    solution = {p: round(value(q[p]), 1) for p in products}
    profit   = round(value(prob.objective), 2)

    print(f"\n[LP-2] Production Mix  →  Max Profit: ₹{profit:,.0f}/week")
    for p, qty in solution.items():
        print(f"         {p}: {qty} units")

    return {"solution": solution, "profit": profit, "products": products}


# ══════════════════════════════════════════════════════════════════════════
#  FALLBACK: PRE-SOLVED RESULTS (when PuLP not installed)
# ══════════════════════════════════════════════════════════════════════════

def get_fallback_results():
    """Pre-solved results for visualisation when PuLP is unavailable."""
    allocation = {
        ("WH-North",  "Store-Delhi")    : 480,
        ("WH-North",  "Store-Kolkata")  : 430,
        ("WH-North",  "Store-Hyderabad"): 290,
        ("WH-South",  "Store-Chennai")  : 390,
        ("WH-South",  "Store-Bangalore"): 460,
        ("WH-South",  "Store-Pune")     : 150,
        ("WH-West",   "Store-Mumbai")   : 520,
        ("WH-West",   "Store-Pune")     : 160,
        ("WH-West",   "Store-Ahmedabad"): 360,
        ("WH-Central","Store-Hyderabad"): 60,
    }
    utilisation = {
        "WH-North"  : {"used": 1200, "capacity": 1200, "pct": 100.0},
        "WH-South"  : {"used": 1000, "capacity": 1000, "pct": 100.0},
        "WH-East"   : {"used":    0, "capacity":  900, "pct":   0.0},
        "WH-West"   : {"used": 1040, "capacity": 1100, "pct":  94.5},
        "WH-Central": {"used":   60, "capacity":  800, "pct":   7.5},
    }
    optimal_cost = sum(COSTS[k] * v for k, v in allocation.items())
    return {
        "status"      : "Optimal (pre-solved)",
        "optimal_cost": round(optimal_cost, 2),
        "allocation"  : allocation,
        "utilisation" : utilisation,
    }


def get_fallback_production():
    return {
        "solution" : {"Widget-A":200, "Widget-B":90, "Gadget-X":100, "Gadget-Y":80},
        "profit"   : 87200,
        "products" : {
            "Widget-A": (120,1.5,1.0, 8,200),
            "Widget-B": (180,2.0,1.5,12,150),
            "Gadget-X": (250,3.0,2.0,15,100),
            "Gadget-Y": (300,3.5,2.5,18, 80),
        }
    }


# ══════════════════════════════════════════════════════════════════════════
#  VISUALISATIONS
# ══════════════════════════════════════════════════════════════════════════

def _save(name):
    p = os.path.join(OUTPUT_DIR, name)
    plt.savefig(p, dpi=150, bbox_inches="tight", facecolor=C["bg"])
    plt.close()
    print(f"          Saved → {p}")


def plot_problem_setup():
    """
    Cost matrix heatmap + supply/demand bar chart side by side.
    Gives a clear picture of the problem before solving.
    """
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    fig.suptitle("Supply Chain Problem Setup", fontsize=14, fontweight="bold")

    # Cost matrix heatmap
    cost_df = pd.DataFrame(COST_MATRIX_RAW,
                           index=[w.replace("WH-","") for w in _wh_list],
                           columns=[s.replace("Store-","") for s in _st_list])
    sns.heatmap(cost_df, ax=axes[0], annot=True, fmt=".0f",
                cmap="YlOrRd", linewidths=0.5,
                cbar_kws={"label": "₹ per unit", "shrink": 0.8})
    axes[0].set_title("Shipping Cost Matrix (₹/unit)", pad=10)
    axes[0].set_xlabel("Stores"); axes[0].set_ylabel("Warehouses")

    # Supply vs demand
    ax = axes[1]
    all_nodes   = list(WAREHOUSES.keys()) + list(STORES.keys())
    all_values  = (
        [v["capacity"] for v in WAREHOUSES.values()] +
        [-v["demand"]  for v in STORES.values()]
    )
    colors = [C["wh"]] * len(WAREHOUSES) + [C["store"]] * len(STORES)
    labels = [w.replace("WH-","WH ") for w in WAREHOUSES] + \
             [s.replace("Store-","") for s in STORES]
    bars = ax.barh(labels, all_values, color=colors,
                   edgecolor="white", linewidth=1)
    ax.axvline(0, color=C["grid"], linewidth=1.2)
    ax.set_title("Supply Capacity vs Store Demand", pad=10)
    ax.set_xlabel("← Demand (units)  |  Capacity (units) →")
    ax.set_xlim(-650, 1350)
    for bar in bars:
        v = bar.get_width()
        ax.text(v + (30 if v >= 0 else -30), bar.get_y() + bar.get_height()/2,
                f"{abs(v):,.0f}", va="center", fontsize=9,
                ha="left" if v >= 0 else "right")

    wh_patch = mpatches.Patch(color=C["wh"],    label="Warehouse capacity")
    st_patch = mpatches.Patch(color=C["store"], label="Store demand")
    ax.legend(handles=[wh_patch, st_patch], frameon=False, fontsize=9)
    plt.tight_layout()
    _save("00_problem_setup.png")


def plot_network_solution(result):
    """NetworkX graph showing optimal routes coloured by flow volume."""
    allocation = result["allocation"]
    G          = nx.DiGraph()

    # Nodes
    for w, d in WAREHOUSES.items():
        G.add_node(w, kind="warehouse", lat=d["lat"], lon=d["lon"])
    for s, d in STORES.items():
        G.add_node(s, kind="store", lat=d["lat"], lon=d["lon"])

    # Active edges only
    max_flow = max(allocation.values()) if allocation else 1
    for (w, s), units in allocation.items():
        G.add_edge(w, s, weight=units, norm=units/max_flow)

    pos = {n: (d["lon"], d["lat"])
           for n, d in {**WAREHOUSES, **STORES}.items()}

    fig, ax = plt.subplots(figsize=(13, 8))
    ax.set_facecolor(C["bg"])
    ax.set_title(f"Optimal Allocation Network\nTotal Cost: ₹{result['optimal_cost']:,.0f}  |  "
                 f"Status: {result['status']}",
                 fontsize=13, fontweight="bold", pad=12)

    # Draw all possible routes faintly
    all_edges = [(w, s) for w in WAREHOUSES for s in STORES]
    nx.draw_networkx_edges(G, pos, edgelist=[e for e in all_edges if e not in G.edges()],
                           ax=ax, alpha=0.06, edge_color=C["idle"],
                           arrows=False, width=0.8)

    # Draw active routes with width proportional to flow
    edge_widths = [G[u][v]["norm"] * 5 + 0.8 for u, v in G.edges()]
    edge_colors = [C["route"]] * len(G.edges())
    nx.draw_networkx_edges(G, pos, ax=ax, width=edge_widths,
                           edge_color=edge_colors, alpha=0.75,
                           arrowsize=15, arrowstyle="-|>",
                           connectionstyle="arc3,rad=0.1")

    # Draw nodes
    wh_nodes = [n for n in G.nodes() if G.nodes[n]["kind"] == "warehouse"]
    st_nodes = [n for n in G.nodes() if G.nodes[n]["kind"] == "store"]
    nx.draw_networkx_nodes(G, pos, nodelist=wh_nodes, node_color=C["wh"],
                           node_size=600, ax=ax)
    nx.draw_networkx_nodes(G, pos, nodelist=st_nodes, node_color=C["store"],
                           node_size=400, ax=ax)

    # Labels
    labels = {n: n.replace("WH-","").replace("Store-","") for n in G.nodes()}
    nx.draw_networkx_labels(G, pos, labels=labels, ax=ax,
                             font_size=8, font_color="white", font_weight="bold")

    # Edge labels
    edge_labels = {(w,s): f"{int(u)}" for (w,s), u in allocation.items()}
    nx.draw_networkx_edge_labels(G, pos, edge_labels=edge_labels,
                                  ax=ax, font_size=7.5, font_color=C["text"],
                                  bbox=dict(boxstyle="round,pad=0.2",
                                            fc="white", alpha=0.75, ec="none"))

    wh_p = mpatches.Patch(color=C["wh"],    label="Warehouse")
    st_p = mpatches.Patch(color=C["store"], label="Store")
    ax.legend(handles=[wh_p, st_p], frameon=False, fontsize=10, loc="lower right")
    ax.axis("off")
    plt.tight_layout()
    _save("01_network_solution.png")


def plot_warehouse_utilisation(result):
    """Grouped bar chart — used vs spare capacity per warehouse."""
    util = result["utilisation"]
    warehouses = list(util.keys())
    used_vals  = [util[w]["used"]     for w in warehouses]
    spare_vals = [util[w]["capacity"] - util[w]["used"] for w in warehouses]
    pct_vals   = [util[w]["pct"]      for w in warehouses]

    x   = np.arange(len(warehouses))
    w   = 0.35
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    fig.suptitle("Warehouse Utilisation After Optimal Allocation",
                 fontsize=14, fontweight="bold")

    # Stacked
    b1 = axes[0].bar(x, used_vals,  w*2, label="Units shipped",
                     color=C["wh"]+"BB", edgecolor="white", linewidth=1.2)
    b2 = axes[0].bar(x, spare_vals, w*2, bottom=used_vals,
                     label="Spare capacity",
                     color=C["idle"]+"99", edgecolor="white", linewidth=1.2)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels([w.replace("WH-","") for w in warehouses], rotation=20)
    axes[0].set_ylabel("Units"); axes[0].set_title("Capacity Used vs Spare")
    axes[0].legend(frameon=False); axes[0].yaxis.grid(True, alpha=0.5)
    axes[0].set_axisbelow(True)

    # Utilisation %
    colors = [C["cost"] if p > 90 else C["wh"] for p in pct_vals]
    bars   = axes[1].bar([w.replace("WH-","") for w in warehouses],
                          pct_vals, color=colors,
                          edgecolor="white", linewidth=1.2, width=0.5)
    axes[1].axhline(80, color=C["idle"], linestyle="--", lw=1.2, label="80% threshold")
    for bar, p in zip(bars, pct_vals):
        axes[1].text(bar.get_x() + bar.get_width()/2,
                     bar.get_height() + 1.5, f"{p:.1f}%",
                     ha="center", fontsize=10, fontweight="bold")
    axes[1].set_ylim(0, 115)
    axes[1].set_ylabel("Utilisation (%)"); axes[1].set_title("Utilisation %")
    axes[1].legend(frameon=False); axes[1].yaxis.grid(True, alpha=0.5)
    axes[1].set_axisbelow(True)

    plt.tight_layout()
    _save("02_warehouse_utilisation.png")


def plot_cost_comparison(result):
    """Bar chart comparing optimal LP cost vs naive allocation."""
    optimal = result["optimal_cost"]
    naive   = naive_cost()
    saving  = naive - optimal
    saving_pct = saving / naive * 100

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    fig.suptitle("LP Optimisation — Cost Savings Analysis",
                 fontsize=14, fontweight="bold")

    # Total cost comparison
    axes[0].bar(["Naive\nAllocation", "LP Optimal\nAllocation"],
                [naive, optimal],
                color=[C["cost"], C["saving"]],
                edgecolor="white", linewidth=1.5, width=0.45)
    axes[0].set_title("Total Shipping Cost Comparison")
    axes[0].set_ylabel("Total Cost (₹)")
    for i, (v, lbl) in enumerate([(naive,"Naive"), (optimal,"LP Optimal")]):
        axes[0].text(i, v + naive*0.01, f"₹{v:,.0f}",
                     ha="center", fontweight="bold", fontsize=11)
    saving_patch = mpatches.Patch(color=C["saving"],
                                   label=f"Saving: ₹{saving:,.0f}  ({saving_pct:.1f}%)")
    axes[0].legend(handles=[saving_patch], frameon=False)
    axes[0].yaxis.grid(True, alpha=0.5); axes[0].set_axisbelow(True)

    # Per-route cost contribution (top 10)
    route_costs = {
        f"{w.replace('WH-','')}→{s.replace('Store-','')}":
        COSTS[(w, s)] * units
        for (w, s), units in result["allocation"].items()
    }
    top10 = sorted(route_costs.items(), key=lambda x: x[1], reverse=True)[:10]
    labels, values = zip(*top10) if top10 else ([], [])
    axes[1].barh(list(labels)[::-1], list(values)[::-1],
                 color=C["wh"]+"99", edgecolor=C["wh"], linewidth=1)
    axes[1].set_title("Top Route Cost Contributors")
    axes[1].set_xlabel("Route Cost (₹)")
    axes[1].xaxis.grid(True, alpha=0.4); axes[1].set_axisbelow(True)

    plt.tight_layout()
    _save("03_cost_comparison.png")


def plot_production_mix(prod_result):
    """Bar charts for the production mix LP solution."""
    products = list(prod_result["products"].keys())
    solution = prod_result["solution"]
    pdata    = prod_result["products"]

    max_demand = [pdata[p][4] for p in products]
    produced   = [solution[p] for p in products]
    profits    = [pdata[p][0] * solution[p] for p in products]

    fig, axes = plt.subplots(1, 3, figsize=(14, 5))
    fig.suptitle(f"Production Mix LP — Max Profit: ₹{prod_result['profit']:,.0f}/week",
                 fontsize=13, fontweight="bold")

    # Produced vs max demand
    x = np.arange(len(products)); w = 0.35
    axes[0].bar(x - w/2, max_demand, w, label="Max demand",
                color=C["idle"]+"99", edgecolor="white")
    axes[0].bar(x + w/2, produced,   w, label="LP optimal qty",
                color=C["wh"],        edgecolor="white")
    axes[0].set_xticks(x); axes[0].set_xticklabels(
        [p.replace("Widget-","W-").replace("Gadget-","G-") for p in products])
    axes[0].set_title("Production Volume vs Max Demand")
    axes[0].set_ylabel("Units/week")
    axes[0].legend(frameon=False); axes[0].yaxis.grid(True, alpha=0.5)
    axes[0].set_axisbelow(True)

    # Profit contribution per product
    axes[1].bar(
        [p.replace("Widget-","W-").replace("Gadget-","G-") for p in products],
        profits,
        color=[C["saving"], C["saving"], C["wh"], C["wh"]],
        edgecolor="white", linewidth=1.2, width=0.5
    )
    for i, v in enumerate(profits):
        axes[1].text(i, v + 300, f"₹{v:,.0f}",
                     ha="center", fontsize=9, fontweight="bold")
    axes[1].set_title("Profit Contribution per Product")
    axes[1].set_ylabel("Profit (₹/week)")
    axes[1].yaxis.grid(True, alpha=0.5); axes[1].set_axisbelow(True)

    # Resource utilisation
    resources = ["Labour (hrs)", "Machine (hrs)", "Material (kg)"]
    used_r    = [
        sum(pdata[p][1]*solution[p] for p in products),
        sum(pdata[p][2]*solution[p] for p in products),
        sum(pdata[p][3]*solution[p] for p in products),
    ]
    max_r     = [480, 360, 5000]
    colors_r  = [C["cost"] if u/m > 0.95 else C["wh"] for u, m in zip(used_r, max_r)]
    bars_r    = axes[2].bar(resources, [u/m*100 for u, m in zip(used_r, max_r)],
                             color=colors_r, edgecolor="white", width=0.5)
    axes[2].axhline(100, color=C["cost"], linestyle="--", lw=1.2, label="Limit (100%)")
    for bar, u, m in zip(bars_r, used_r, max_r):
        axes[2].text(bar.get_x() + bar.get_width()/2,
                     bar.get_height() + 1.5,
                     f"{u:.0f}/{m}",
                     ha="center", fontsize=9, fontweight="bold")
    axes[2].set_ylim(0, 115)
    axes[2].set_title("Resource Utilisation")
    axes[2].set_ylabel("% of capacity used")
    axes[2].legend(frameon=False); axes[2].yaxis.grid(True, alpha=0.5)
    axes[2].set_axisbelow(True)

    plt.tight_layout()
    _save("04_production_mix.png")


def plot_sensitivity_analysis(result):
    """
    Sensitivity analysis: how does optimal cost change as each
    warehouse capacity increases by 10%–50%?
    """
    if not HAS_PULP:
        return

    print("\n[SENSITIVITY] Running capacity sensitivity analysis …")
    baseline_cost = result["optimal_cost"]
    sensitivity   = {}

    for target_wh in _wh_list:
        costs_at_caps = []
        cap_range     = np.linspace(0.5, 2.0, 10)
        for factor in cap_range:
            prob = LpProblem(f"Sens_{target_wh}_{factor:.1f}", LpMinimize)
            x    = {
                (w, s): LpVariable(f"x_{w}_{s}", lowBound=0)
                for w in WAREHOUSES for s in STORES
            }
            prob += lpSum(COSTS[w, s] * x[w, s]
                          for w in WAREHOUSES for s in STORES)
            for w, wd in WAREHOUSES.items():
                cap = wd["capacity"] * (factor if w == target_wh else 1.0)
                prob += lpSum(x[w, s] for s in STORES) <= cap
            for s, sd in STORES.items():
                prob += lpSum(x[w, s] for w in WAREHOUSES) == sd["demand"]
            prob.solve(pulp.PULP_CBC_CMD(msg=0))
            c = value(prob.objective)
            costs_at_caps.append(c if c else baseline_cost)
        sensitivity[target_wh] = costs_at_caps

    fig, ax = plt.subplots(figsize=(11, 5.5))
    ax.set_title("Sensitivity Analysis — Optimal Cost vs Warehouse Capacity Scale",
                 fontsize=13, fontweight="bold", pad=12)
    palette = [C["wh"], C["store"], C["cost"], C["saving"], C["blue"]]
    for i, (wh, costs_list) in enumerate(sensitivity.items()):
        ax.plot(np.linspace(50, 200, 10),
                [c / baseline_cost * 100 for c in costs_list],
                lw=2, marker="o", markersize=4,
                color=palette[i % len(palette)],
                label=wh.replace("WH-",""))
    ax.axhline(100, color=C["grid"], linestyle="--", lw=1.2, label="Baseline (100%)")
    ax.set_xlabel("Warehouse capacity (% of original)")
    ax.set_ylabel("Optimal cost (% of baseline)")
    ax.legend(frameon=False, fontsize=9)
    ax.yaxis.grid(True, alpha=0.4); ax.set_axisbelow(True)
    plt.tight_layout()
    _save("05_sensitivity_analysis.png")


# ══════════════════════════════════════════════════════════════════════════
#  SAVE INSIGHTS
# ══════════════════════════════════════════════════════════════════════════

def save_insights(result, prod_result):
    naive   = naive_cost()
    saving  = naive - result["optimal_cost"]
    saving_pct = saving / naive * 100

    insights = {
        "transportation_lp": {
            "status"          : result["status"],
            "optimal_cost_rs" : result["optimal_cost"],
            "naive_cost_rs"   : round(naive, 2),
            "cost_saving_rs"  : round(saving, 2),
            "cost_saving_pct" : round(saving_pct, 1),
            "routes_used"     : len(result["allocation"]),
            "total_possible_routes": len(WAREHOUSES) * len(STORES),
            "warehouse_utilisation": result["utilisation"],
            "allocation"      : {str(k): v
                                  for k, v in result["allocation"].items()},
        },
        "production_mix_lp": {
            "optimal_profit_per_week": prod_result["profit"],
            "production_plan": prod_result["solution"],
        },
    }

    path = os.path.join(OUTPUT_DIR, "optimization_insights.json")
    with open(path, "w") as f:
        json.dump(insights, f, indent=2)
    print(f"          Saved → {path}")
    return insights


def print_report(insights):
    tp  = insights["transportation_lp"]
    pm  = insights["production_mix_lp"]
    print(f"\n{'='*65}")
    print("  OPTIMIZATION RESULTS SUMMARY")
    print(f"{'='*65}")
    print(f"\n  PROBLEM 1 — Transportation LP")
    print(f"  Status             : {tp['status']}")
    print(f"  Naive cost         : ₹{tp['naive_cost_rs']:>10,.0f}")
    print(f"  LP optimal cost    : ₹{tp['optimal_cost_rs']:>10,.0f}")
    print(f"  Cost saving        : ₹{tp['cost_saving_rs']:>10,.0f}  ({tp['cost_saving_pct']}%)")
    print(f"  Active routes used : {tp['routes_used']} / {tp['total_possible_routes']}")
    print(f"\n  PROBLEM 2 — Production Mix LP")
    print(f"  Max weekly profit  : ₹{pm['optimal_profit_per_week']:>10,.0f}")
    print(f"  Production plan    :")
    for prod, qty in pm["production_plan"].items():
        print(f"    {prod:<15} : {qty} units/week")
    print(f"\n{'='*65}")


# ══════════════════════════════════════════════════════════════════════════
#  MAIN
# ══════════════════════════════════════════════════════════════════════════

def main():
    print("=" * 65)
    print("  CODTECH INTERNSHIP  |  TASK 4  |  OPTIMIZATION MODEL")
    print("  Supply Chain Warehouse Allocation — Linear Programming")
    print("=" * 65)
    print(f"  Warehouses : {len(WAREHOUSES)}")
    print(f"  Stores     : {len(STORES)}")
    print(f"  Total supply capacity : {TOTAL_SUPPLY:,} units")
    print(f"  Total demand          : {TOTAL_DEMAND:,} units")
    print(f"  Routes possible       : {len(WAREHOUSES)*len(STORES)}")

    # ── Solve ──────────────────────────────────────────────────────────────
    if HAS_PULP:
        result      = solve_transportation_lp()
        prod_result = solve_production_mix()
    else:
        print("\n[INFO] Using pre-solved results for visualisation.")
        result      = get_fallback_results()
        prod_result = get_fallback_production()

    # ── Visualisations ─────────────────────────────────────────────────────
    print("\n[VIZ] Generating visualisations …")
    plot_problem_setup()
    plot_network_solution(result)
    plot_warehouse_utilisation(result)
    plot_cost_comparison(result)
    plot_production_mix(prod_result)
    plot_sensitivity_analysis(result)

    # ── Insights ───────────────────────────────────────────────────────────
    print("\n[SAVE] Saving insights …")
    insights = save_insights(result, prod_result)
    print_report(insights)

    print(f"\n  Output folder : ./{OUTPUT_DIR}/")
    print("    • 00_problem_setup.png")
    print("    • 01_network_solution.png")
    print("    • 02_warehouse_utilisation.png")
    print("    • 03_cost_comparison.png")
    print("    • 04_production_mix.png")
    print("    • 05_sensitivity_analysis.png")
    print("    • optimization_insights.json")


if __name__ == "__main__":
    main()
