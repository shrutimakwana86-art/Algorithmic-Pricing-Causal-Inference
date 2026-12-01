import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.optimize import minimize
from econml.dml import LinearDML
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier

# Page Configuration
st.set_page_config(
    page_title="Algorithmic Pricing Causal Engine",
    page_icon="📈",
    layout="wide"
)

st.title("📈 Algorithmic Pricing & Causal Inference Engine")
st.markdown(
    "Interactive Counterfactual Simulator & Policy Engine using **Synthetic Control Methods** and **Double Machine Learning (DML)**."
)

# Load Data with Caching
@st.cache_data
def load_data():
    return pd.read_csv("data/regional_pricing_data.csv")

df = load_data()

# Train DML Model with Caching
@st.cache_resource
def train_dml_model(data):
    Y = data["revenue"].values
    T = data["treatment"].values
    X = data[["demand_index", "competitor_price"]].values
    dml = LinearDML(
        model_y=RandomForestRegressor(n_estimators=100, random_state=42),
        model_t=RandomForestClassifier(n_estimators=100, random_state=42),
        discrete_treatment=True,
        random_state=42
    )
    dml.fit(Y, T, X=X)
    return dml

dml_model = train_dml_model(df)

# ==========================================
# SIDEBAR: "What-If" Scenario Simulator Controls
# ==========================================
st.sidebar.header("🎛️ 'What-If' Pricing Simulator")
st.sidebar.markdown("Adjust market conditions to simulate causal pricing impact:")

sim_demand = st.sidebar.slider(
    "Market Demand Index",
    min_value=float(df["demand_index"].min()),
    max_value=float(df["demand_index"].max()),
    value=float(df["demand_index"].mean()),
    step=1.0
)

sim_comp_price = st.sidebar.slider(
    "Competitor Price ($)",
    min_value=float(df["competitor_price"].min()),
    max_value=float(df["competitor_price"].max()),
    value=float(df["competitor_price"].mean()),
    step=0.5
)

intervention_day = st.sidebar.slider(
    "Synthetic Control Intervention Day",
    min_value=50,
    max_value=85,
    value=70,
    step=1
)

price_elasticity_adj = st.sidebar.slider(
    "Simulated Price Elasticity Adjustment (%)",
    min_value=-20,
    max_value=30,
    value=0,
    step=5
)

# ==========================================
# SECTION 1: Real-Time "What-If" CATE Prediction
# ==========================================
st.subheader("1. Real-Time 'What-If' Causal Lift & Policy Recommendation")

base_cate = float(dml_model.effect(np.array([[sim_demand, sim_comp_price]]))[0])
adjusted_cate = base_cate * (1 + price_elasticity_adj / 100.0)

col1, col2, col3 = st.columns(3)
col1.metric("Simulated Demand Index", f"{sim_demand:.1f}")
col2.metric("Competitor Price", f"${sim_comp_price:.2f}")
col3.metric(
    "Predicted Causal Lift (CATE)",
    f"{adjusted_cate:+.2f} units/day",
    delta="Positive Lift" if adjusted_cate > 0 else "Negative Lift (Avoid)",
    delta_color="normal" if adjusted_cate > 0 else "inverse"
)

if adjusted_cate > 0:
    st.success(
        f"**Policy Recommendation: DEPLOY DYNAMIC PRICING** — Under these market conditions, dynamic pricing generates an expected net gain of **+{adjusted_cate:.2f} revenue units/day**."
    )
else:
    st.error(
        f"**Policy Recommendation: KEEP STATIC PRICING** — Deploying dynamic pricing here causes an expected loss of **{adjusted_cate:.2f} revenue units/day** due to price sensitivity."
    )

st.markdown("---")

# ==========================================
# SECTION 2: Interactive Synthetic Control Counterfactual
# ==========================================
st.subheader("2. Synthetic Control: Actual vs. Counterfactual Revenue Trajectory")

pivot_df = df.pivot(index="day", columns="city", values="revenue")
target_city = "Ahmedabad"
donors = [c for c in pivot_df.columns if c != target_city]

pre_df = pivot_df.loc[pivot_df.index <= intervention_day]
X_pre = pre_df[donors].values
y_pre = pre_df[target_city].values

def loss(w):
    return np.mean((y_pre - X_pre @ w) ** 2)

res = minimize(
    loss,
    np.ones(len(donors)) / len(donors),
    method="SLSQP",
    bounds=[(0, 1) for _ in donors],
    constraints={"type": "eq", "fun": lambda w: np.sum(w) - 1}
)
weights = res.x
synthetic_rev = pivot_df[donors].values @ weights
actual_rev = pivot_df[target_city].values
days = pivot_df.index.values

post_mask = days > intervention_day
avg_post_lift = np.mean(actual_rev[post_mask] - synthetic_rev[post_mask])
pre_mspe = np.mean((actual_rev[~post_mask] - synthetic_rev[~post_mask]) ** 2)

m1, m2, m3 = st.columns(3)
m1.metric("Pre-Treatment MSPE", f"{pre_mspe:.2f}")
m2.metric("Post-Intervention Avg Gap", f"{avg_post_lift:+.2f} units/day")
m3.metric("Donor Weights (Surat / Vadodara / Rajkot)", f"{weights[0]:.2f} / {weights[1]:.2f} / {weights[2]:.2f}")

fig, ax = plt.subplots(figsize=(11, 4.2))
ax.plot(days, actual_rev, label="Actual Ahmedabad (Treated)", color="#1f77b4", linewidth=2.2)
ax.plot(days, synthetic_rev, label="Synthetic Ahmedabad (Counterfactual)", color="#ff7f0e", linestyle="--", linewidth=2.2)
ax.axvline(x=intervention_day, color="red", linestyle=":", linewidth=1.8, label=f"Intervention (Day {intervention_day})")
ax.set_xlabel("Day")
ax.set_ylabel("Daily Revenue")
ax.set_title(f"Actual vs. Synthetic Counterfactual Trajectory (Cutoff: Day {intervention_day})")
ax.legend()
ax.grid(alpha=0.3)
st.pyplot(fig)

st.markdown("---")

# ==========================================
# SECTION 3: Validation & Executive Summary Tabs
# ==========================================
st.subheader("3. Robustness Validation & Policy Summary")
tab1, tab2, tab3 = st.tabs(["Causal DAG", "Refutation & Placebo Tests", "Policy Simulation Summary"])

with tab1:
    st.image("outputs/causal_dag.png", caption="Causal Directed Acyclic Graph (DoWhy)", use_container_width=True)

with tab2:
    st.image("outputs/refutation_placebo_plot.png", caption="In-Space Placebo Validation Across Cities", use_container_width=True)

with tab3:
    st.image("outputs/policy_simulation.png", caption="CATE Decision Boundary & Total Strategy Revenue", use_container_width=True)
    policy_df = pd.read_csv("outputs/policy_recommendations.csv")
    st.dataframe(policy_df, use_container_width=True)