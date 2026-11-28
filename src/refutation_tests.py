import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from dowhy import CausalModel
from scipy.optimize import minimize

# Ensure outputs directory exists
os.makedirs("outputs", exist_ok=True)

# 1. Load dataset
df = pd.read_csv("data/regional_pricing_data.csv")
print("Dataset loaded successfully for Week 3 Refutation & Placebo Tests.")

# ==========================================
# PART A: DoWhy Refutation Tests
# ==========================================
causal_graph = """
digraph {
    demand_index -> treatment;
    demand_index -> revenue;
    competitor_price -> treatment;
    competitor_price -> revenue;
    treatment -> our_price;
    treatment -> revenue;
    our_price -> revenue;
}
"""

model = CausalModel(
    data=df,
    treatment="treatment",
    outcome="revenue",
    graph=causal_graph
)

identified_estimand = model.identify_effect(proceed_when_unidentifiable=True)
estimate = model.estimate_effect(
    identified_estimand,
    method_name="backdoor.linear_regression"
)
print(f"\nOriginal Causal Estimate (Linear Backdoor): {estimate.value:.2f}")

# Refutation 1: Add Random Common Cause
refute_random = model.refute_estimate(
    identified_estimand,
    estimate,
    method_name="random_common_cause",
    random_seed=42
)
print("\n--- Refutation 1: Random Common Cause ---")
print(refute_random)

# Refutation 2: Data Subset Refuter (80% sample)
refute_subset = model.refute_estimate(
    identified_estimand,
    estimate,
    method_name="data_subset_refuter",
    subset_fraction=0.8,
    random_seed=42
)
print("\n--- Refutation 2: Data Subset Refuter ---")
print(refute_subset)

# ==========================================
# PART B: In-Space Placebo Test (Synthetic Control)
# ==========================================
pivot_df = df.pivot(index="day", columns="city", values="revenue")
cities = list(pivot_df.columns)
pre_period = pivot_df.loc[pivot_df.index <= 70]
post_period = pivot_df.loc[pivot_df.index > 70]

def get_synthetic_gap(target_city):
    donors = [c for c in cities if c != target_city]
    X_pre = pre_period[donors].values
    y_pre = pre_period[target_city].values

    def loss(weights):
        return np.mean((y_pre - X_pre @ weights) ** 2)

    init_w = np.ones(len(donors)) / len(donors)
    bounds = [(0, 1) for _ in donors]
    constraints = {"type": "eq", "fun": lambda w: np.sum(w) - 1}

    res = minimize(loss, init_w, method="SLSQP", bounds=bounds, constraints=constraints)
    weights = res.x

    synthetic_series = pivot_df[donors].values @ weights
    gap = pivot_df[target_city].values - synthetic_series
    post_lift = np.mean(gap[pivot_df.index > 70])
    return gap, post_lift

placebo_gaps = {}
placebo_lifts = {}

print("\n--- In-Space Placebo Test Results (Post-Treatment Avg Lift) ---")
for city in cities:
    gap, lift = get_synthetic_gap(city)
    placebo_gaps[city] = gap
    placebo_lifts[city] = lift
    role = "TREATED" if city == "Ahmedabad" else "Placebo Control"
    print(f"{city} ({role}): {lift:.2f} revenue units/day")

# ==========================================
# PART C: Plot In-Space Placebo Comparison
# ==========================================
plt.figure(figsize=(10, 5.5))
days = pivot_df.index.values

for city in cities:
    if city == "Ahmedabad":
        plt.plot(days, placebo_gaps[city], color="#D9534F", linewidth=2.5, label="Ahmedabad (Actual Treated)")
    else:
        plt.plot(days, placebo_gaps[city], color="#888888", linestyle="--", alpha=0.7, label=f"{city} (Placebo Control)")

plt.axvline(x=70, color="black", linestyle=":", linewidth=1.5, label="Intervention Day (Day 70)")
plt.axhline(y=0, color="black", linewidth=0.8)
plt.title("In-Space Placebo Test: Treatment Effect Gap Across Cities", fontsize=12, fontweight="bold")
plt.xlabel("Day")
plt.ylabel("Revenue Gap (Actual - Synthetic)")
plt.legend(loc="lower left")
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig("outputs/refutation_placebo_plot.png", dpi=300)
print("\nPlacebo plot saved successfully to 'outputs/refutation_placebo_plot.png'!")