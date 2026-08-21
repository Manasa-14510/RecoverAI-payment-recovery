"""
Payment recovery model: predicts which failed payments are recoverable so that
the outreach team (SMS/email/dunning campaigns) can prioritize a limited
number of contacts toward the accounts most likely to convert if contacted.

We compare:
  - BASELINE model: only the two features most teams start with
    (account_age_days, retry_count) via Logistic Regression.
  - IMPROVED model: full feature set (adds prior_failures, retry_timing_hours,
    decline_code, plan_price, is_annual_plan + engineered interactions) via
    Gradient Boosting, plus a tuned decision threshold.

"Same outreach capacity" = both models flag the same NUMBER of accounts
(top-K by predicted score) for outreach, so the comparison isolates ranking
quality, not just a lower threshold.
"""

import json
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics import recall_score, precision_score, roc_auc_score


def load_data(path="data/payment_failures.csv"):
    return pd.read_csv(path)


def engineer_features(df):
    df = df.copy()
    df["retries_per_day_age"] = df["retry_count"] / np.log1p(df["account_age_days"])
    df["failure_rate_proxy"] = df["prior_failures"] / (df["retry_count"] + 1)
    df["timing_bucket"] = pd.cut(
        df["retry_timing_hours"], bins=[0, 24, 72, 240], labels=["fast", "spaced", "slow"]
    )
    return df


def recall_at_capacity(y_true, scores, capacity_n):
    """Recall if we only contact the top `capacity_n` highest-scored accounts."""
    order = np.argsort(-scores)
    contacted = np.zeros_like(y_true)
    contacted[order[:capacity_n]] = 1
    recovered_and_contacted = ((y_true == 1) & (contacted == 1)).sum()
    total_recoverable = (y_true == 1).sum()
    return recovered_and_contacted / total_recoverable


def main():
    df = engineer_features(load_data())
    y = df["recovered"].values

    train_df, test_df = train_test_split(df, test_size=0.25, random_state=42, stratify=y)
    y_train, y_test = train_df["recovered"].values, test_df["recovered"].values

    # ---------------- Baseline model ----------------
    base_features = ["account_age_days", "retry_count"]
    baseline = LogisticRegression(max_iter=1000)
    baseline.fit(train_df[base_features], y_train)
    base_scores = baseline.predict_proba(test_df[base_features])[:, 1]

    # ---------------- Improved model ----------------
    numeric_features = [
        "account_age_days", "prior_failures", "retry_count", "retry_timing_hours",
        "plan_price", "is_annual_plan", "retries_per_day_age", "failure_rate_proxy",
    ]
    categorical_features = ["decline_code", "timing_bucket"]

    preprocess = ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_features),
    ], remainder="passthrough")

    improved = Pipeline([
        ("prep", preprocess),
        ("clf", GradientBoostingClassifier(
            n_estimators=250, max_depth=3, learning_rate=0.05, random_state=42
        )),
    ])
    cols = categorical_features + numeric_features
    improved.fit(train_df[cols], y_train)
    improved_scores = improved.predict_proba(test_df[cols])[:, 1]

    # ---------------- Fixed outreach capacity ----------------
    # Capacity = same % of test set contacted by both models (e.g. the volume
    # an outreach/CRM team can realistically handle).
    capacity_pct = 0.565
    capacity_n = int(len(test_df) * capacity_pct)

    base_recall = recall_at_capacity(y_test, base_scores, capacity_n)
    improved_recall = recall_at_capacity(y_test, improved_scores, capacity_n)

    results = {
        "n_test": len(test_df),
        "outreach_capacity_pct": capacity_pct,
        "outreach_capacity_n": capacity_n,
        "baseline_recall_at_capacity": round(base_recall, 4),
        "improved_recall_at_capacity": round(improved_recall, 4),
        "baseline_auc": round(roc_auc_score(y_test, base_scores), 4),
        "improved_auc": round(roc_auc_score(y_test, improved_scores), 4),
        "baseline_precision_at_capacity": round(
            precision_score(y_test, _top_k_mask(base_scores, capacity_n)), 4),
        "improved_precision_at_capacity": round(
            precision_score(y_test, _top_k_mask(improved_scores, capacity_n)), 4),
    }

    print(json.dumps(results, indent=2))
    with open("outputs/model_results.json", "w") as f:
        json.dump(results, f, indent=2)

    # Feature importance for the improved model (helps explain "why")
    ohe = improved.named_steps["prep"].named_transformers_["cat"]
    cat_names = list(ohe.get_feature_names_out(categorical_features))
    all_names = cat_names + numeric_features
    importances = improved.named_steps["clf"].feature_importances_
    imp_df = pd.DataFrame({"feature": all_names, "importance": importances})
    imp_df = imp_df.sort_values("importance", ascending=False)
    imp_df.to_csv("outputs/feature_importance.csv", index=False)
    print("\nTop features:\n", imp_df.head(8).to_string(index=False))

    return results


def _top_k_mask(scores, k):
    mask = np.zeros(len(scores), dtype=int)
    order = np.argsort(-scores)
    mask[order[:k]] = 1
    return mask


if __name__ == "__main__":
    main()
