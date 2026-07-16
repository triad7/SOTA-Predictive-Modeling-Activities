## Activity 1: Model Comparison on a Real Dataset

## **Context:** For nearly a decade, gradient-boosted decision trees (XGBoost, LightGBM, CatBoost) dominated tabular ML. Tabular Foundation Models (TFMs) like TabPFN v2 now challenge that dominance on small-to-medium datasets by using in-context learning — a single forward pass with no gradient updates or tuning. The crossover point between "TabPFN wins" and "GBDT wins" is roughly around a few thousand rows. This activity builds intuition for exactly where that crossover sits.

## **Objective:** Develop hands-on intuition for when GBDTs outperform TFMs and vice versa.


import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import openml
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import LabelEncoder
import xgboost as xgb
import lightgbm as lgb
from tabpfn import TabPFNClassifier

# 1. Download a public tabular dataset from OpenML
dataset = openml.datasets.get_dataset(31)  # credit-g
X, y, categorical_indicator, attribute_names = dataset.get_data(
    target=dataset.default_target_attribute
)

# Encode categoricals and target
for col in X.select_dtypes(include=["category", "object"]).columns:
    X[col] = LabelEncoder().fit_transform(X[col].astype(str))
y = LabelEncoder().fit_transform(y)

# 2. Split into train (80%) / test (20%)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

def evaluate_model(model_name, model, X_tr, y_tr, X_te, y_te):
    start = time.time()
    model.fit(X_tr, y_tr)
    train_time = time.time() - start
    proba = model.predict_proba(X_te)[:, 1]
    auc = roc_auc_score(y_te, proba)
    return {"model": model_name, "auc": auc, "train_time_s": train_time}

# 3 & 4. Train vanilla XGBoost, LightGBM, TabPFN v2 — no tuning — measure AUC & time
results = []
results.append(evaluate_model("XGBoost", xgb.XGBClassifier(eval_metric="logloss"),
                               X_train, y_train, X_test, y_test))
results.append(evaluate_model("LightGBM", lgb.LGBMClassifier(verbosity=-1),
                               X_train, y_train, X_test, y_test))
results.append(evaluate_model("TabPFN v2", TabPFNClassifier(device="cpu"),
                               X_train, y_train, X_test, y_test))

results_df = pd.DataFrame(results)
print("Full training set results:\n", results_df)

# 5. Reduce training set to 200 rows and repeat
X_train_small, _, y_train_small, _ = train_test_split(
    X_train, y_train, train_size=200, random_state=42, stratify=y_train
)
small_results = []
small_results.append(evaluate_model("XGBoost (200 rows)", xgb.XGBClassifier(eval_metric="logloss"),
                                     X_train_small, y_train_small, X_test, y_test))
small_results.append(evaluate_model("LightGBM (200 rows)", lgb.LGBMClassifier(verbosity=-1),
                                     X_train_small, y_train_small, X_test, y_test))
small_results.append(evaluate_model("TabPFN v2 (200 rows)", TabPFNClassifier(device="cpu"),
                                     X_train_small, y_train_small, X_test, y_test))
print("\n200-row training set results:\n", pd.DataFrame(small_results))

# 6. Learning curve: performance vs. training set size
train_sizes = [100, 200, 400, 800, 1600, len(X_train)]
curve_records = []
for n in train_sizes:
    n = min(n, len(X_train))
    X_sub, _, y_sub, _ = train_test_split(
        X_train, y_train, train_size=n, random_state=42, stratify=y_train
    )
    for name, model in [
        ("XGBoost", xgb.XGBClassifier(eval_metric="logloss")),
        ("LightGBM", lgb.LGBMClassifier(verbosity=-1)),
        ("TabPFN v2", TabPFNClassifier(device="cpu")),
    ]:
        model.fit(X_sub, y_sub)
        auc = roc_auc_score(y_test, model.predict_proba(X_test)[:, 1])
        curve_records.append({"n_train": n, "model": name, "auc": auc})

curve_df = pd.DataFrame(curve_records)
plt.figure(figsize=(8, 5))
for name, grp in curve_df.groupby("model"):
    plt.plot(grp["n_train"], grp["auc"], marker="o", label=name)
plt.xlabel("Training set size")
plt.ylabel("Test ROC-AUC")
plt.title("Learning Curve: TabPFN vs GBDTs")
plt.legend()
plt.tight_layout()
plt.savefig("activity1_learning_curve.png", dpi=150)
plt.show()


## Activity 2: Explaining a Loan Default Model

## Context: SHAP (SHapley Additive exPlanations) is the gold-standard, model-agnostic explanation framework, grounded in cooperative game theory. `TreeExplainer` gives exact, fast attributions for GBDTs. Explainability isn't a post-hoc checkbox — it's how you catch a model relying on a proxy for a protected attribute, or debug a confidently wrong prediction.

 
## Objective: Build fluency with SHAP's full toolkit and learn to identify surprising model behaviour.


import shap
import xgboost as xgb
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.datasets import fetch_openml

# 7. Load a binary classification dataset with 10+ features (UCI Credit / German credit)
data = fetch_openml("credit-g", version=1, as_frame=True)
X = pd.get_dummies(data.data, drop_first=True)
y = (data.target == "good").astype(int)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# 8. Train XGBoost + generate SHAP values via TreeExplainer
model = xgb.XGBClassifier(eval_metric="logloss")
model.fit(X_train, y_train)

explainer = shap.TreeExplainer(model)
shap_values = explainer(X_test)

# 9. Four plots: beeswarm, bar chart, waterfall, dependence
shap.plots.beeswarm(shap_values, show=False)
import matplotlib.pyplot as plt
plt.tight_layout(); plt.savefig("activity2_beeswarm.png", dpi=150); plt.close()

shap.plots.bar(shap_values, show=False)
plt.tight_layout(); plt.savefig("activity2_bar.png", dpi=150); plt.close()

shap.plots.waterfall(shap_values[0], show=False)
plt.tight_layout(); plt.savefig("activity2_waterfall.png", dpi=150); plt.close()

top_feature = X_test.columns[np.argmax(np.abs(shap_values.values).mean(axis=0))]
shap.plots.scatter(shap_values[:, top_feature], show=False)
plt.tight_layout(); plt.savefig("activity2_dependence.png", dpi=150); plt.close()

# 10. Top interaction pair via shap_interaction_values()
interaction_values = explainer.shap_interaction_values(X_test)
mean_abs_interaction = np.abs(interaction_values).mean(axis=0)
np.fill_diagonal(mean_abs_interaction, 0)  # ignore main effects
i, j = np.unravel_index(np.argmax(mean_abs_interaction), mean_abs_interaction.shape)
print(f"Top interacting feature pair: {X_test.columns[i]} <-> {X_test.columns[j]}")

# 11. Find a confident-but-wrong prediction; explain with waterfall
proba = model.predict_proba(X_test)[:, 1]
pred = (proba > 0.5).astype(int)
wrong_confident = np.where((pred != y_test.values) & (np.abs(proba - 0.5) > 0.4))[0]
if len(wrong_confident) > 0:
    idx = wrong_confident[0]
    shap.plots.waterfall(shap_values[idx], show=False)
    plt.tight_layout(); plt.savefig("activity2_wrong_confident_waterfall.png", dpi=150); plt.close()
    print(f"Confident-but-wrong instance index: {idx}, "
          f"predicted proba={proba[idx]:.2f}, true label={y_test.values[idx]}")

# 12. Bonus: Logistic Regression comparison
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

logreg = LogisticRegression(max_iter=1000)
logreg.fit(X_train_scaled, y_train)

linear_explainer = shap.LinearExplainer(logreg, X_train_scaled)
linear_shap_values = linear_explainer(X_test_scaled)
linear_shap_values.feature_names = list(X_test.columns)

shap.plots.beeswarm(linear_shap_values, show=False)
plt.tight_layout(); plt.savefig("activity2_logreg_beeswarm.png", dpi=150); plt.close()

## Activity 3: Stability Challenge — SHAP vs. LIME

## Context: LIME approximates a black-box model locally with a linear model fit on perturbed samples. It's fast and intuitive but its neighbourhood is defined heuristically, so explanations can be unstable — rerunning LIME on the same input can give different results. This activity quantifies that instability against SHAP directly.

## Objective: Understand the trade-offs between global consistency (SHAP) and local approximation quality (LIME).


import lime
import lime.lime_tabular
import shap
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

# Reuses model, X_train, X_test, y_train, y_test, explainer from Activity 2

# 13. LIME explanations for 10 instances
lime_explainer = lime.lime_tabular.LimeTabularExplainer(
    training_data=X_train.values,
    feature_names=X_train.columns.tolist(),
    class_names=["bad", "good"],
    mode="classification",
)

instances = X_test.iloc[:10]
lime_top_features = {}
for i in range(10):
    exp = lime_explainer.explain_instance(
        instances.iloc[i].values, model.predict_proba, num_features=len(X_train.columns)
    )
    # rank features by absolute weight
    ranking = sorted(exp.as_list(), key=lambda x: -abs(x[1]))
    lime_top_features[i] = [f[0] for f in ranking]

# 14. SHAP waterfall plots for the same 10 instances
shap_values_10 = explainer(instances)
import matplotlib.pyplot as plt
for i in range(10):
    shap.plots.waterfall(shap_values_10[i], show=False)
    plt.tight_layout(); plt.savefig(f"activity3_shap_waterfall_{i}.png", dpi=150); plt.close()

# 15. Table: top 3 features per instance, SHAP vs LIME
shap_top_features = {}
for i in range(10):
    order = np.argsort(-np.abs(shap_values_10.values[i]))
    shap_top_features[i] = [X_test.columns[j] for j in order]

comparison_table = pd.DataFrame({
    "instance": range(10),
    "shap_top3": [shap_top_features[i][:3] for i in range(10)],
    "lime_top3": [lime_top_features[i][:3] for i in range(10)],
})
print(comparison_table)

# 16. Rank correlation between SHAP and LIME rankings
def feature_rank_map(ranked_list, all_features):
    return {f: rank for rank, f in enumerate(ranked_list) if f in all_features}

correlations = []
all_features = list(X_train.columns)
for i in range(10):
    shap_ranks = [shap_top_features[i].index(f) for f in all_features]
    # LIME feature strings include conditions e.g. "duration > 24" — extract raw names
    lime_raw = [next((f for f in all_features if f in raw), raw) for raw in lime_top_features[i]]
    lime_ranks = [lime_raw.index(f) if f in lime_raw else len(lime_raw) for f in all_features]
    corr, _ = spearmanr(shap_ranks, lime_ranks)
    correlations.append(corr)

print("Mean Spearman rank correlation (SHAP vs LIME):", np.nanmean(correlations))

# 17. Retrain with 20% of data removed; re-run both; measure ranking change
X_train_reduced, _, y_train_reduced, _ = train_test_split(
    X_train, y_train, test_size=0.2, random_state=99
)
model_reduced = xgb.XGBClassifier(eval_metric="logloss")
model_reduced.fit(X_train_reduced, y_train_reduced)
explainer_reduced = shap.TreeExplainer(model_reduced)
shap_values_reduced = explainer_reduced(instances)

lime_explainer_reduced = lime.lime_tabular.LimeTabularExplainer(
    training_data=X_train_reduced.values,
    feature_names=X_train_reduced.columns.tolist(),
    class_names=["bad", "good"],
    mode="classification",
)

rank_shift_records = []
for i in range(10):
    orig_order = shap_top_features[i][:3]
    new_order_idx = np.argsort(-np.abs(shap_values_reduced.values[i]))
    new_order = [X_test.columns[j] for j in new_order_idx][:3]
    overlap = len(set(orig_order) & set(new_order))
    rank_shift_records.append({"instance": i, "shap_top3_overlap_after_retrain": overlap})

print(pd.DataFrame(rank_shift_records))

## Activity 4: Calibration Audit and Conformal Prediction Sets

## Context: A model that says "95% confident" when it's wrong is worse than one that says "60% confident." Calibration measures whether predicted probabilities match empirical frequencies. Conformal prediction (CP) goes further — it wraps *any* trained model and produces a prediction *set* with a distribution-free, finite-sample coverage guarantee (e.g., ≥90% of the time the true label is in the set), which is stronger than a Bayesian credible interval.

## Objective: Experience the difference between overconfident models and well-calibrated uncertainty.


import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.calibration import calibration_curve, CalibratedClassifierCV
from sklearn.metrics import brier_score_loss
from sklearn.model_selection import train_test_split

# Reuses model, X_train, X_test, y_train, y_test from Activity 2

# 22. Reliability diagram for the XGBoost model
proba_uncalibrated = model.predict_proba(X_test)[:, 1]
frac_pos, mean_pred = calibration_curve(y_test, proba_uncalibrated, n_bins=10)

plt.figure(figsize=(6, 6))
plt.plot([0, 1], [0, 1], "k--", label="Perfectly calibrated")
plt.plot(mean_pred, frac_pos, marker="o", label="XGBoost (uncalibrated)")
plt.xlabel("Mean predicted probability")
plt.ylabel("Fraction of positives")
plt.legend()
plt.title("Reliability Diagram — Before Calibration")
plt.tight_layout()
plt.savefig("activity4_reliability_before.png", dpi=150)
plt.close()

# 23. Expected Calibration Error (ECE)
def expected_calibration_error(y_true, y_prob, n_bins=10):
    bins = np.linspace(0, 1, n_bins + 1)
    ece = 0.0
    for lo, hi in zip(bins[:-1], bins[1:]):
        mask = (y_prob >= lo) & (y_prob < hi)
        if mask.sum() == 0:
            continue
        bin_acc = y_true[mask].mean()
        bin_conf = y_prob[mask].mean()
        ece += (mask.sum() / len(y_prob)) * abs(bin_acc - bin_conf)
    return ece

ece_before = expected_calibration_error(y_test.values, proba_uncalibrated)
print(f"ECE before calibration: {ece_before:.4f}")
print("Over/under-confident:", "over-confident" if
      proba_uncalibrated.mean() > y_test.mean() else "under-confident")

# 24. Platt scaling
X_train_fit, X_cal, y_train_fit, y_cal = train_test_split(
    X_train, y_train, test_size=0.25, random_state=42, stratify=y_train
)
base_model = xgb.XGBClassifier(eval_metric="logloss")
base_model.fit(X_train_fit, y_train_fit)

calibrated_model = CalibratedClassifierCV(base_model, method="sigmoid", cv="prefit")
calibrated_model.fit(X_cal, y_cal)

proba_calibrated = calibrated_model.predict_proba(X_test)[:, 1]
frac_pos_c, mean_pred_c = calibration_curve(y_test, proba_calibrated, n_bins=10)

plt.figure(figsize=(6, 6))
plt.plot([0, 1], [0, 1], "k--", label="Perfectly calibrated")
plt.plot(mean_pred_c, frac_pos_c, marker="o", label="XGBoost (Platt-scaled)")
plt.xlabel("Mean predicted probability")
plt.ylabel("Fraction of positives")
plt.legend()
plt.title("Reliability Diagram — After Platt Scaling")
plt.tight_layout()
plt.savefig("activity4_reliability_after.png", dpi=150)
plt.close()

ece_after = expected_calibration_error(y_test.values, proba_calibrated)
print(f"ECE after Platt scaling: {ece_after:.4f}")

# 25. Split conformal prediction
alpha = 0.1
cal_proba = base_model.predict_proba(X_cal)[:, 1]
# nonconformity score for classification: 1 - P(true class)
true_class_proba_cal = np.where(y_cal.values == 1, cal_proba, 1 - cal_proba)
nonconformity_scores = 1 - true_class_proba_cal
q_hat = np.quantile(nonconformity_scores, np.ceil((1 - alpha) * (len(nonconformity_scores) + 1)) / len(nonconformity_scores))

def conformal_prediction_set(proba_pos, q_hat):
    """Return which classes {0,1} are included in the prediction set."""
    proba_class0 = 1 - proba_pos
    proba_class1 = proba_pos
    included = []
    if (1 - proba_class0) <= q_hat:
        included.append(0)
    if (1 - proba_class1) <= q_hat:
        included.append(1)
    return included if included else [int(proba_pos > 0.5)]  # fallback

# 26. Report prediction sets for 20 test points
test_proba = base_model.predict_proba(X_test)[:, 1]
records = []
for i in range(20):
    pred_set = conformal_prediction_set(test_proba[i], q_hat)
    records.append({
        "index": i,
        "prediction_set": pred_set,
        "set_size": len(pred_set),
        "true_label": int(y_test.values[i]),
    })
report_df = pd.DataFrame(records)
print(report_df)

# 27. Empirical coverage over the full test set
all_sets = [conformal_prediction_set(p, q_hat) for p in test_proba]
coverage = np.mean([y_test.values[i] in all_sets[i] for i in range(len(y_test))])
print(f"Empirical coverage: {coverage:.3f} (target >= {1 - alpha})")

## Activity 5: Diagnosing a Confounded Business Model

## Context: Standard ML answers "given X, what is Y?" (association). Business decisions need "if I do X, what happens to Y?" (intervention). A model can be highly accurate and still recommend the wrong action if it's trained on confounded, associational data. DoWhy's four-step workflow (model → identify → estimate → refute) turns this into a disciplined, falsifiable process.

## Objective: Experience first-hand how a high-accuracy predictive model can recommend the wrong action.

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score
import dowhy
from dowhy import CausalModel

np.random.seed(42)

# 31. Synthetic dataset: income (confounder) -> received_discount (treatment) -> purchased (outcome)
#     income also directly affects purchased
n = 1000
income = np.random.normal(50000, 15000, n)
income_scaled = (income - income.mean()) / income.std()

# Discount is more likely to be given to higher-income customers (confounding)
prob_discount = 1 / (1 + np.exp(-(income_scaled)))
received_discount = np.random.binomial(1, prob_discount)

# Purchase is driven by income AND a modest true effect of the discount
prob_purchase = 1 / (1 + np.exp(-(1.5 * income_scaled + 0.4 * received_discount - 0.5)))
purchased = np.random.binomial(1, prob_purchase)

df = pd.DataFrame({
    "income": income,
    "received_discount": received_discount,
    "purchased": purchased,
})

# 32. Train a GBM to predict purchased — check accuracy
X = df[["income", "received_discount"]]
y = df["purchased"]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

gbm = GradientBoostingClassifier()
gbm.fit(X_train, y_train)
auc = roc_auc_score(y_test, gbm.predict_proba(X_test)[:, 1])
print(f"GBM test ROC-AUC: {auc:.3f}")

# 33. Feature importances
importances = pd.Series(gbm.feature_importances_, index=X.columns)
print("Feature importances:\n", importances.sort_values(ascending=False))

# 34. Naive difference-in-means estimate
naive_effect = (
    df.loc[df.received_discount == 1, "purchased"].mean()
    - df.loc[df.received_discount == 0, "purchased"].mean()
)
print(f"Naive estimate (mean diff): {naive_effect:.3f}")
print("This is NOT a valid causal estimate: income confounds both discount and purchase.")

# 35. Draw a DAG: income -> received_discount, income -> purchased, received_discount -> purchased
causal_graph = """
digraph {
income -> received_discount;
income -> purchased;
received_discount -> purchased;
}
"""

model = CausalModel(
    data=df,
    treatment="received_discount",
    outcome="purchased",
    graph=causal_graph,
)

# 36. Four-step DoWhy workflow
identified_estimand = model.identify_effect(proceed_when_unidentifiable=True)
print(identified_estimand)

causal_estimate = model.estimate_effect(
    identified_estimand,
    method_name="backdoor.propensity_score_matching",
)
print("Causal estimate (propensity score matching):", causal_estimate.value)

refutation = model.refute_estimate(
    identified_estimand,
    causal_estimate,
    method_name="random_common_cause",
)
print(refutation)

placebo_refutation = model.refute_estimate(
    identified_estimand,
    causal_estimate,
    method_name="placebo_treatment_refuter",
    placebo_type="permute",
)
print(placebo_refutation)

# 37. Compare naive vs. causal estimate
print(f"\nNaive (associational) estimate: {naive_effect:.3f}")
print(f"DoWhy (causal) estimate:        {causal_estimate.value:.3f}")
print(f"Difference:                     {naive_effect - causal_estimate.value:.3f}")

## Activity 6: Build a Leakage-Free Evaluation Pipeline

## Context: The single most common source of over-optimistic ML results is leakage — information from the test set (or the future) contaminating training. A random split on temporal data, or fitting a scaler before splitting, both silently inflate reported performance. `sklearn.Pipeline` enforces the golden rule: fit all preprocessing only on training data.

## Objective: Develop habits that prevent the most common source of invalid ML results.


import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import roc_auc_score
import xgboost as xgb

# 38. Load / simulate a time-series-flavoured dataset
np.random.seed(0)
n = 3000
dates = pd.date_range("2024-01-01", periods=n, freq="h")
X_raw = pd.DataFrame({
    "feature_1": np.random.normal(0, 1, n) + np.linspace(0, 2, n),  # drifts over time
    "feature_2": np.random.normal(5, 2, n),
    "feature_3": np.random.uniform(0, 1, n),
})
# Target depends on features AND drifts (concept drift) over time
drift_term = np.linspace(0, 1.5, n)
logits = 0.8 * X_raw["feature_1"] + 0.3 * X_raw["feature_2"] - drift_term
y_raw = (1 / (1 + np.exp(-logits)) > 0.5).astype(int)
df = X_raw.copy()
df["date"] = dates
df["target"] = y_raw

# 39. Random split baseline
X = df[["feature_1", "feature_2", "feature_3"]]
y = df["target"]
X_train_r, X_test_r, y_train_r, y_test_r = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
model_random = xgb.XGBClassifier(eval_metric="logloss")
model_random.fit(X_train_r, y_train_r)
auc_random = roc_auc_score(y_test_r, model_random.predict_proba(X_test_r)[:, 1])
print(f"Random split test ROC-AUC: {auc_random:.3f}")

# 40. Temporal split
cutoff = df["date"].quantile(0.8)
train_mask = df["date"] < cutoff
X_train_t, y_train_t = X[train_mask], y[train_mask]
X_test_t, y_test_t = X[~train_mask], y[~train_mask]

model_temporal = xgb.XGBClassifier(eval_metric="logloss")
model_temporal.fit(X_train_t, y_train_t)
auc_temporal = roc_auc_score(y_test_t, model_temporal.predict_proba(X_test_t)[:, 1])
print(f"Temporal split test ROC-AUC: {auc_temporal:.3f}")
print(f"Gap (random - temporal): {auc_random - auc_temporal:.3f}")

# 41. Deliberate preprocessing leakage: scale on full dataset BEFORE split
scaler_leaky = StandardScaler()
X_scaled_leaky = pd.DataFrame(scaler_leaky.fit_transform(X), columns=X.columns)
X_train_l, X_test_l, y_train_l, y_test_l = train_test_split(
    X_scaled_leaky, y, test_size=0.2, random_state=42, stratify=y
)
model_leaky = xgb.XGBClassifier(eval_metric="logloss")
model_leaky.fit(X_train_l, y_train_l)
auc_leaky = roc_auc_score(y_test_l, model_leaky.predict_proba(X_test_l)[:, 1])
print(f"Leaky-preprocessing test ROC-AUC: {auc_leaky:.3f}")

# 42. Fix with sklearn Pipeline (fit only on train)
pipeline = Pipeline([
    ("scaler", StandardScaler()),
    ("model", xgb.XGBClassifier(eval_metric="logloss")),
])
pipeline.fit(X_train_r, y_train_r)  # fit_transform on train only inside the pipeline
auc_clean = roc_auc_score(y_test_r, pipeline.predict_proba(X_test_r)[:, 1])
print(f"Clean pipeline test ROC-AUC: {auc_clean:.3f}")
print(f"Leaky vs clean difference: {auc_leaky - auc_clean:.3f}")

# 43. Bonus: train on first 6 months, evaluate month by month (concept drift)
df_sorted = df.sort_values("date").reset_index(drop=True)
split_date = df_sorted["date"].min() + pd.Timedelta(days=180)
train_df = df_sorted[df_sorted["date"] < split_date]
test_df = df_sorted[df_sorted["date"] >= split_date].copy()

model_drift = xgb.XGBClassifier(eval_metric="logloss")
model_drift.fit(train_df[["feature_1", "feature_2", "feature_3"]], train_df["target"])

test_df["month"] = test_df["date"].dt.to_period("M")
monthly_auc = []
for month, grp in test_df.groupby("month"):
    if grp["target"].nunique() < 2:
        continue
    proba = model_drift.predict_proba(grp[["feature_1", "feature_2", "feature_3"]])[:, 1]
    monthly_auc.append({"month": str(month), "auc": roc_auc_score(grp["target"], proba)})

monthly_df = pd.DataFrame(monthly_auc)
plt.figure(figsize=(8, 5))
plt.plot(monthly_df["month"], monthly_df["auc"], marker="o")
plt.xticks(rotation=45)
plt.ylabel("ROC-AUC")
plt.title("Performance by Month — Observing Concept Drift")
plt.tight_layout()
plt.savefig("activity6_concept_drift.png", dpi=150)
plt.close()
print(monthly_df)


## Activity 7: End-to-End Integrated Project

## Context: This activity strings together all five pillars — prediction, explainability, uncertainty, causation, and evaluation rigor — into one project, mirroring a real deployment. The code below uses the "marketing: predict churn, estimate effect of a retention offer" domain as a worked template; swap in healthcare or finance data as you prefer.

## Objective: Integrate all five parts into a single real-world-style project from data to deployed recommendation.


import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import roc_auc_score
import xgboost as xgb
import shap
from dowhy import CausalModel

np.random.seed(1)

# --- Simulated marketing dataset: churn prediction + retention offer effect ---
n = 2000
tenure_months = np.random.exponential(24, n)
monthly_spend = np.random.normal(60, 20, n).clip(5)
support_tickets = np.random.poisson(1.5, n)
# retention offer more likely given to high-spend, high-tenure customers (confounding)
offer_prob = 1 / (1 + np.exp(-(0.02 * tenure_months + 0.03 * monthly_spend - 3)))
retention_offer = np.random.binomial(1, offer_prob)
# churn depends on tenure, tickets, and TRUE causal effect of the offer
churn_logit = -0.03 * tenure_months + 0.3 * support_tickets - 0.02 * monthly_spend - 0.6 * retention_offer
churn = np.random.binomial(1, 1 / (1 + np.exp(-churn_logit)))

df = pd.DataFrame({
    "tenure_months": tenure_months,
    "monthly_spend": monthly_spend,
    "support_tickets": support_tickets,
    "retention_offer": retention_offer,
    "churn": churn,
})

# ===== PHASE 1: PREDICTION =====
feature_cols = ["tenure_months", "monthly_spend", "support_tickets", "retention_offer"]
X, y = df[feature_cols], df["churn"]
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

pipeline = Pipeline([
    ("scaler", StandardScaler()),
    ("model", xgb.XGBClassifier(eval_metric="logloss")),
])
pipeline.fit(X_train, y_train)
auc = roc_auc_score(y_test, pipeline.predict_proba(X_test)[:, 1])
print(f"Phase 1 — Test ROC-AUC: {auc:.3f}")

# ===== PHASE 2: EXPLAINABILITY =====
raw_model = pipeline.named_steps["model"]
X_test_scaled = pd.DataFrame(
    pipeline.named_steps["scaler"].transform(X_test), columns=feature_cols
)
explainer = shap.TreeExplainer(raw_model)
shap_values = explainer(X_test_scaled)

shap.plots.beeswarm(shap_values, show=False)
plt.tight_layout(); plt.savefig("activity7_shap_beeswarm.png", dpi=150); plt.close()

mean_abs_shap = np.abs(shap_values.values).mean(axis=0)
top_features = pd.Series(mean_abs_shap, index=feature_cols).sort_values(ascending=False)
print("Phase 2 — Top features by mean |SHAP|:\n", top_features)
print("Flag: retention_offer is a treatment variable, not a proxy for a protected "
      "attribute — but its inclusion as a *predictive* feature must not be confused "
      "with its *causal* effect (see Phase 4).")

# ===== PHASE 3: UNCERTAINTY =====
X_train_fit, X_cal, y_train_fit, y_cal = train_test_split(
    X_train, y_train, test_size=0.25, random_state=42, stratify=y_train
)
base_model = xgb.XGBClassifier(eval_metric="logloss")
base_model.fit(X_train_fit, y_train_fit)

calibrated = CalibratedClassifierCV(base_model, method="sigmoid", cv="prefit")
calibrated.fit(X_cal, y_cal)

alpha = 0.1
cal_proba = base_model.predict_proba(X_cal)[:, 1]
true_class_proba_cal = np.where(y_cal.values == 1, cal_proba, 1 - cal_proba)
nonconformity_scores = 1 - true_class_proba_cal
q_hat = np.quantile(
    nonconformity_scores,
    np.ceil((1 - alpha) * (len(nonconformity_scores) + 1)) / len(nonconformity_scores),
)

test_proba = base_model.predict_proba(X_test)[:, 1]
risk_rank = np.argsort(-test_proba)[:10]  # 10 highest-risk (highest churn proba)

def conformal_set(p, q_hat):
    included = []
    if (1 - (1 - p)) <= q_hat:
        included.append(0)
    if (1 - p) <= q_hat:
        included.append(1)
    return included if included else [int(p > 0.5)]

print("\nPhase 3 — Conformal prediction sets for the 10 highest-risk customers:")
for idx in risk_rank:
    pred_set = conformal_set(test_proba[idx], q_hat)
    print(f"  customer {idx}: churn_proba={test_proba[idx]:.2f}, "
          f"prediction_set={pred_set}")

# ===== PHASE 4: CAUSAL =====
causal_graph = """
digraph {
tenure_months -> retention_offer;
monthly_spend -> retention_offer;
tenure_months -> churn;
monthly_spend -> churn;
support_tickets -> churn;
retention_offer -> churn;
}
"""
causal_model = CausalModel(
    data=df, treatment="retention_offer", outcome="churn", graph=causal_graph
)
identified_estimand = causal_model.identify_effect(proceed_when_unidentifiable=True)
causal_estimate = causal_model.estimate_effect(
    identified_estimand, method_name="backdoor.propensity_score_matching"
)
refute = causal_model.refute_estimate(
    identified_estimand, causal_estimate, method_name="random_common_cause"
)

naive_effect = (
    df.loc[df.retention_offer == 1, "churn"].mean()
    - df.loc[df.retention_offer == 0, "churn"].mean()
)
print(f"\nPhase 4 — Naive associational effect of offer on churn: {naive_effect:.3f}")
print(f"Phase 4 — DoWhy causal effect of offer on churn:        {causal_estimate.value:.3f}")
print(refute)

# ===== PHASE 5: REPORT =====
report = f"""
CHURN RISK MODEL — EXECUTIVE SUMMARY
=====================================
What the model predicts: probability that a customer churns in the next period.
Model performance: ROC-AUC = {auc:.2f} on held-out test data.

How confident it is: For our 10 highest-risk customers, we report a calibrated
prediction SET (not just a point estimate) that is guaranteed to contain the
true outcome at least 90% of the time.

What drives predictions: {', '.join(top_features.index[:3])} are the strongest
drivers of predicted churn risk, based on SHAP attribution.

What actions are actually causally effective: Our causal analysis (DoWhy,
propensity-score matching, stress-tested with a random-common-cause refutation)
estimates the retention offer reduces churn probability by
{abs(causal_estimate.value):.2f}, compared to a naive estimate of
{abs(naive_effect):.2f} that does not correct for confounding by tenure and spend.
Recommendation: target the offer using the causal estimate, not the naive
correlation, to avoid over- or under-investing in retention spend.
"""
print(report)
with open("activity7_stakeholder_report.txt", "w") as f:
    f.write(report)


