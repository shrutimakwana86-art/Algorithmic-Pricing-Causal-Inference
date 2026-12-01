import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from econml.dml import LinearDML
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier

# Ensure outputs directory exists
os.makedirs("outputs", exist_ok=True)

# 1. Load dataset
df = pd.read_csv("data/regional_pricing_data.csv")
print("Dataset loaded successfully for Week 4 Pricing Policy & CATE Simulation.")

# 2. Estimate Heterogeneous Treatment Effects (CATE) using LinearDML
Y = df["revenue"].values
T = df["treatment"].values
X = df[["demand_index", "competitor_price"]].values  # Effect modifiers / Confounders

dml = LinearDML(
    model_y=RandomForestRegressor(n_estimators=100, random_state=42),
    model_t=RandomForestClassifier(n_estimators=100, random_state=42),
    discrete_treatment=True,
    random_state=42
)
dml.fit(Y, T, X=X)

# Predict Conditional Average Treatment Effect (CATE) for each observation
df["predicted_cate"] = dml.effect(X)

# 3. Define Optimal Pricing Policy Rule
# Apply Dynamic Pricing ONLY when predicted CATE > 0 (positive expected revenue lift)
df["recommended_action"] = np.where(df["predicted_cate"] > 0, "Deploy Dynamic Pricing", "Keep Static Pricing")

# Calculate Expected Revenue under 3 Strategies:
# (a) Always Static Pricing (Baseline)
# (b) Always Dynamic Pricing (Blanket Rollout)
# (c) Causal Policy-Driven Pricing (Targeted Rollout)
baseline_revenue = df["revenue"].values - (df["treatment"].values * df["predicted_cate"].values)
always_dynamic_rev = baseline_revenue + df["predicted_cate"].values
policy_driven_rev = baseline_revenue + np.where(df["predicted_cate"] > 0, df["predicted_cate"].values, 0)

total_baseline = np.sum(baseline_revenue)
total_always_dyn = np.sum(always_dynamic_rev)
total_policy_rev = np.sum(policy_driven_rev)

policy_gain_vs_static = total_policy_rev - total_baseline
policy_gain_vs_blanket = total_policy_rev - total_always_dyn

print("\n--- Business Policy Simulation Results (Total Revenue Across Panel) ---")
print(f"1. Always Static Pricing (Baseline):      {total_baseline:,.2f}")
print(f"2. Always Dynamic Pricing (Blanket):      {total_always_dyn:,.2f}")
print(f"3. Causal Policy-Driven Pricing (Smart):  {total_policy_rev:,.2f}")
print(f"--> Net Gain over Static Baseline:       +{policy_gain_vs_static:,.2f} units")
print(f"--> Net Gain over Blanket Rollout:       +{policy_gain_vs_blanket:,.2f} units")

# 4. Summarize Policy Rules by Demand Regime
df["demand_regime"] = pd.qcut(df["demand_index"], q=3, labels=["Low Demand", "Medium Demand", "High Demand"])
policy_summary = df.groupby("demand_regime", observed=False).agg(
    Avg_Demand_Index=("demand_index", "mean"),
    Avg_Competitor_Price=("competitor_price", "mean"),
    Avg_CATE_Lift=("predicted_cate", "mean"),
    Deploy_Share_Pct=("predicted_cate", lambda s: np.mean(s > 0) * 100)
).reset_index()

policy_summary.to_csv("outputs/policy_recommendations.csv", index=False)
print("\nPolicy summary saved to 'outputs/policy_recommendations.csv':")
print(policy_summary.to_string(index=False))

# 5. Visualize Decision Boundary & Strategy Comparison
fig, axes = plt.subplots(1, 2, figsize=(13, 5))

# Left Panel: Decision Boundary (Demand Index vs Competitor Price)
deploy_mask = df["predicted_cate"] > 0
axes[0].scatter(
    df.loc[deploy_mask, "demand_index"],
    df.loc[deploy_mask, "competitor_price"],
    color="#2CA02C", alpha=0.75, label="Deploy Dynamic Pricing (CATE > 0)"
)
axes[0].scatter(
    df.loc[~deploy_mask, "demand_index"],
    df.loc[~deploy_mask, "competitor_price"],
    color="#D9534F", alpha=0.75, label="Keep Static Pricing (CATE <= 0)"
)
axes[0].set_title("Causal Decision Boundary by Market State", fontsize=11, fontweight="bold")
axes[0].set_xlabel("Market Demand Index")
axes[0].set_ylabel("Competitor Price")
axes[0].legend(loc="best", fontsize=8.5)
axes[0].grid(alpha=0.3)

# Right Panel: Total Revenue Comparison Bar Chart
strategies = ["Always Static\n(Baseline)", "Always Dynamic\n(Blanket)", "Causal Policy\n(Targeted)"]
revenues = [total_baseline, total_always_dyn, total_policy_rev]
colors = ["#7F7F7F", "#3B7EA1", "#2CA02C"]

bars = axes[1].bar(strategies, revenues, color=colors, width=0.5)
axes[1].set_title("Total Projected Revenue by Pricing Strategy", fontsize=11, fontweight="bold")
axes[1].set_ylabel("Total Revenue Units")
axes[1].set_ylim(min(revenues) * 0.92, max(revenues) * 1.04)
axes[1].grid(axis="y", alpha=0.3)

for bar in bars:
    yval = bar.get_height()
    axes[1].text(bar.get_x() + bar.get_width()/2, yval + (max(revenues)*0.005), f"{yval:,.0f}", ha="center", fontweight="bold", fontsize=9)

plt.tight_layout()
plt.savefig("outputs/policy_simulation.png", dpi=300)
print("\nPolicy simulation plot saved to 'outputs/policy_simulation.png'!")