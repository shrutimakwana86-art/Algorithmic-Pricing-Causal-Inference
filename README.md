# Algorithmic Pricing & Causal Inference

An end-to-end econometric and machine learning framework to estimate the true causal impact of dynamic pricing interventions on regional market revenue, separating genuine price effects from seasonal demand and competitor pricing confounders.

---

## Project Architecture & Workflow

1. **Causal Identification (`src/causal_dag.py`)**
   * Modeled structural relationships across 100 days of regional panel data (**Ahmedabad, Surat, Vadodara, Rajkot**).
   * Constructed a Directed Acyclic Graph (DAG) using **DoWhy** to isolate confounding variables (`demand_index` and `competitor_price`) via Backdoor Adjustment.

2. **Counterfactual & ATE Estimation (`src/synthetic_control.py` & `src/dml_estimator.py`)**
   * **Synthetic Control Method:** Constructed a synthetic counterfactual for the treated market (**Ahmedabad**) using optimal donor weights across control cities over a 70-day pre-treatment and 30-day post-treatment window.
   * **Double Machine Learning (LinearDML):** Estimated the Average Treatment Effect (ATE) while controlling for non-linear confounding using Random Forest nuisance models.

3. **Robustness & Refutation Validation (`src/refutation_tests.py`)**
   * **DoWhy Refuters:** Validated model stability using *Random Common Cause* ($p = 0.96$) and *Data Subset Refuter* ($p = 0.88$).
   * **In-Space Placebo Tests:** Evaluated treatment gaps across control cities to verify that observed effects are not driven by random market noise.

---

## Visual Outputs

### 1. Causal Directed Acyclic Graph (DAG)
![Causal DAG](outputs/causal_dag.png)

### 2. Synthetic Control Counterfactual Fit
![Synthetic Control Fit](outputs/synthetic_control_fit.png)

### 3. In-Space Placebo Validation
![In-Space Placebo Test](outputs/refutation_placebo_plot.png)

---

## Repository Structure

```text
Algorithmic-Pricing-Causal-Inference/
├── data/                   # Regional market datasets (pre/post splits)
├── documentation/          # Mid-project report and methodology notes (.docx)
├── outputs/                # Generated DAG, counterfactual, and placebo plots
├── src/                    # Core causal inference & validation scripts
│   ├── generate_data.py
│   ├── causal_dag.py
│   ├── synthetic_control.py
│   ├── dml_estimator.py
│   └── refutation_tests.py
├── requirements.txt        # Python dependencies
└── README.md               # Project overview and results