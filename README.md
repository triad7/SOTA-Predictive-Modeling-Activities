# SOTA Predictive Modeling Guide: Hands-on Activities

This repository contains implementations and experiments covering the advanced pillars of modern predictive modeling: **tabular foundation models**, **interpretability**, **explanation stability**, **uncertainty calibration**, **causal inference**, **leakage-free evaluation pipelines**, and **end-to-end integration**.

All activities are implemented in the self-contained script [activity2.py](file:///c:/Users/Ashutosh/Desktop/SOTA-activities/activity2.py).

---

## Table of Contents
- [Prerequisites & Installation](#prerequisites--installation)
- [Detailed Activities Breakdown](#detailed-activities-breakdown)
  - [Activity 1: GBDTs vs. Tabular Foundation Models](#activity-1-gbdts-vs-tabular-foundation-models)
  - [Activity 2: Explaining a Loan Default Model (SHAP)](#activity-2-explaining-a-loan-default-model-shap)
  - [Activity 3: Stability Challenge (SHAP vs. LIME)](#activity-3-stability-challenge-shap-vs-lime)
  - [Activity 4: Calibration & Conformal Prediction](#activity-4-calibration--conformal-prediction)
  - [Activity 5: Causal Inference vs. Associational ML](#activity-5-causal-inference-vs-associational-ml)
  - [Activity 6: Leakage-Free Validation Pipelines & Concept Drift](#activity-6-leakage-free-validation-pipelines--concept-drift)
  - [Activity 7: End-to-End Integrated Business Project](#activity-7-end-to-end-integrated-business-project)
- [Output Artifacts & Visualization Assets](#output-artifacts--visualization-assets)
- [How to Run](#how-to-run)

---

## Prerequisites & Installation

The experiments utilize a modern stack of machine learning, explanation, and causal inference libraries.

1. **Create and Activate a Virtual Environment:**
   ```bash
   python -m venv .venv
   # On Windows:
   .venv\Scripts\activate
   # On macOS/Linux:
   source .venv/bin/activate
   ```

2. **Install Dependencies:**
   Install the required libraries listed in [requirements.txt](file:///c:/Users/Ashutosh/Desktop/SOTA-activities/requirements.txt):
   ```bash
   pip install -r requirements.txt
   ```

---

## Detailed Activities Breakdown

### Activity 1: GBDTs vs. Tabular Foundation Models
* **Context**: Traditional gradient-boosted decision trees (GBDTs like XGBoost and LightGBM) have long dominated tabular ML. Tabular Foundation Models (TFMs like `TabPFN v2`) challenge this on small-to-medium datasets using in-context learning—making predictions in a single forward pass without gradient updates or tuning.
* **Implementation Details**:
  * Downloads the public `credit-g` (German Credit) dataset from OpenML.
  * Compares un-tuned **XGBoost**, **LightGBM**, and **TabPFN v2** across the full dataset and a downsampled 200-row dataset.
  * Evaluates performance (ROC-AUC) and training/inference latency.
  * Generates a learning curve tracking performance as the training set scales from 100 to 1,600+ instances.
* **Key Takeaway**: TFMs excel in low-data regimes (few hundred samples) where GBDTs struggle with overfitting, whereas GBDTs scale better computationally and performance-wise on larger datasets.

---

### Activity 2: Explaining a Loan Default Model (SHAP)
* **Context**: SHAP (SHapley Additive exPlanations) is a game-theoretic approach to explain individual predictions by allocating payouts (feature contributions) to players (features).
* **Implementation Details**:
  * Trains an XGBoost classifier on dummy-encoded credit data.
  * Implements `TreeExplainer` for fast, exact feature attributions.
  * Generates four key diagnostic visualizations:
    1. **Beeswarm Plot**: Global feature importance and directional impact.
    2. **Bar Chart**: Mean absolute SHAP values for global importance.
    3. **Waterfall Plot**: Step-by-step local attribution for an individual prediction.
    4. **Dependence (Scatter) Plot**: Interactions and non-linear relationship of the top feature.
  * Programmatically discovers the top interacting feature pair using `shap_interaction_values`.
  * Isolates a highly confident but incorrect prediction and explains the failure mode with a waterfall plot.
  * **Bonus**: Fits a standardized Logistic Regression model and visualizes explanations using `LinearExplainer` for comparison.

---

### Activity 3: Stability Challenge (SHAP vs. LIME)
* **Context**: LIME builds local surrogate models on perturbed inputs, while SHAP guarantees local accuracy, missingness, and consistency. This activity quantifies the stability difference.
* **Implementation Details**:
  * Runs both `LimeTabularExplainer` and SHAP `TreeExplainer` on the same 10 test instances.
  * Produces a comparison table showing the top 3 features ranked by importance for each instance under both frameworks.
  * Computes the **Spearman Rank Correlation** between SHAP and LIME feature rankings.
  * Simulates data drift or subset variance by removing 20% of the training data, retrained the models, and measured the overlap (stability) of the top 3 features.
* **Key Takeaway**: SHAP's global consistency makes it highly robust to minor training perturbations, while LIME explanations can exhibit higher variance due to heuristic local sampling.

---

### Activity 4: Calibration & Conformal Prediction
* **Context**: Modern ML models are often overconfident. Calibration ensures predicted probabilities represent actual frequencies. Conformal prediction takes it further, generating a prediction *set* with distribution-free, finite-sample coverage guarantees.
* **Implementation Details**:
  * Generates reliability diagrams and computes **Expected Calibration Error (ECE)** before calibration.
  * Applies **Platt Scaling** (`CalibratedClassifierCV` with sigmoid calibration) on a validation subset and evaluates the post-calibration ECE and reliability curve.
  * Implements **Split Conformal Prediction**:
    * Computes nonconformity scores ($1 - P(\text{true class})$) on calibration data.
    * Computes the conformal quantile $\hat{q}$ for a user-specified error budget $\alpha = 0.10$ (guaranteeing $\ge 90\%$ empirical coverage).
    * Evaluates prediction sets on the test set and prints prediction intervals for 20 sample points.
* **Key Takeaway**: Validates that conformal prediction sets achieve the target coverage guarantees, transforming raw predictions into risk-aware decision sets.

---

### Activity 5: Diagnosing a Confounded Business Model
* **Context**: Traditional ML is associative ("What is $Y$ given $X$?"). Business decisions are causal ("What is $Y$ if we intervene and do $X$?"). In confounded systems, associative models will recommend incorrect business decisions.
* **Implementation Details**:
  * Generates a synthetic dataset containing a customer retention discount scenario: `income` (confounder) affects both `received_discount` (treatment) and `purchased` (outcome).
  * Evaluates a naive Gradient Boosting Machine which overestimates the value of discounts due to confounding.
  * Establishes a Directed Acyclic Graph (DAG) and runs the **DoWhy** causal workflow:
    1. **Model**: Defines the causal graph.
    2. **Identify**: Expresses the causal effect in terms of observed variables (backdoor criteria).
    3. **Estimate**: Computes the causal effect using Propensity Score Matching.
    4. **Refute**: Stress-tests the estimate using the `random_common_cause` and `placebo_treatment_refuter` methods.
* **Key Takeaway**: Illustrates how the naive estimate ($0.29$) differs significantly from the true causal estimate ($0.11$), proving that ignoring confounders leads to expensive business policy mistakes.

---

### Activity 6: Build a Leakage-Free Evaluation Pipeline
* **Context**: Preprocessing or temporal leakage leads to overly optimistic offline evaluation metrics that collapse in production.
* **Implementation Details**:
  * Simulates a time-series-style dataset featuring both feature drift and target concept drift.
  * Evaluates three splitting/processing paradigms:
    1. **Random Train-Test Split**: Inflates test scores because it ignores the temporal aspect.
    2. **Temporal Split**: Splits by time cutoff, demonstrating the impact of drift.
    3. **Pre-scaling Leakage**: Scales features on the entire dataset *before* splitting (a common validation bug).
  * Fixes preprocessing leakage using `sklearn.pipeline.Pipeline`, showing the clean, unbiased ROC-AUC.
  * **Bonus**: Conducts a monthly drift analysis by training on the first 6 months and evaluating month-by-month on subsequent test intervals.

---

### Activity 7: End-to-End Integrated Business Project
* **Context**: Ties all previous methodologies together in a single end-to-end churn prediction and retention offer workflow.
* **Implementation**:
  * **Phase 1 (Prediction)**: Trains an XGBoost churn classifier within a leakage-free scaling Pipeline, reporting test ROC-AUC.
  * **Phase 2 (Explainability)**: Generates SHAP beeswarm plots and extracts global feature importances.
  * **Phase 3 (Uncertainty)**: Calibrates the base model and constructs $90\%$ Conformal Prediction sets for the 10 highest-risk customers.
  * **Phase 4 (Causal Inference)**: Designs a DAG, identifies backdoor paths, estimates the causal impact of the retention offer on churn using propensity matching, and refutes the model.
  * **Phase 5 (Reporting)**: Generates and prints an executive stakeholder summary report, saving it as `activity7_stakeholder_report.txt`.

---

## Output Artifacts & Visualization Assets

Running the script outputs several visualization plots in the root directory:

| Filename | Activity | Description |
| :--- | :--- | :--- |
| `activity1_learning_curve.png` | Activity 1 | Learning curve comparing XGBoost, LightGBM, and TabPFN v2. |
| `activity2_beeswarm.png` | Activity 2 | Global SHAP feature importance & directional impact (XGBoost). |
| `activity2_bar.png` | Activity 2 | Global mean absolute SHAP values bar chart. |
| `activity2_waterfall.png` | Activity 2 | Local SHAP waterfall explanation for test instance 0. |
| `activity2_dependence.png` | Activity 2 | SHAP scatter/dependence plot showing feature interaction trends. |
| `activity2_wrong_confident_waterfall.png` | Activity 2 | Waterfall breakdown explaining a highly confident but wrong prediction. |
| `activity2_logreg_beeswarm.png` | Activity 2 | Global SHAP explanations for the baseline Logistic Regression model. |
| `activity3_shap_waterfall_*.png` | Activity 3 | Ten separate local SHAP waterfall charts for comparison with LIME. |
| `activity4_reliability_before.png` | Activity 4 | Reliability curve / calibration audit of uncalibrated XGBoost. |
| `activity4_reliability_after.png` | Activity 4 | Reliability curve after Platt Scaling calibration. |
| `activity6_concept_drift.png` | Activity 6 | Line chart plotting model performance degradation over time (Concept Drift). |
| `activity7_shap_beeswarm.png` | Activity 7 | Global feature attribution for the integrated churn project. |
| `activity7_stakeholder_report.txt` | Activity 7 | Auto-generated executive report summarizing model metrics, uncertainty, and causal outcomes. |

---

## How to Run

To execute the entire suite of activities and generate the reports/plots, run:

```bash
python activity2.py
```
