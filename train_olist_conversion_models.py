#!/usr/bin/env python3
"""Train baseline sales-conversion classifiers from Olist's historical funnel data.

Source dataset: https://www.kaggle.com/datasets/olistbr/marketing-funnel-olist
Olist Marketing Funnel data are anonymized historical lead and closed-deal records.

This script expects olist_analytics_all_leads.csv created by
prepare_olist_for_odoo.py. The modeling target is *has a recorded closed deal*.
An unmatched lead is NOT necessarily a confirmed lost opportunity.

Inputs are restricted to attributes known at initial contact:
    origin, landing_page_id, first_contact_date (month, weekday).

Avoid leakage: never model won_date, seller_id, sdr_id, sr_id,
lead_type, business_segment or outcome tags as predictors.

This version deliberately splits chronologically, using the oldest 80% for
training and newest 20% for test evaluation. Labels may be right-censored
near the dataset's end, so results are educational, not deployment ready.

Usage:
    python train_olist_conversion_models.py --input-dir .

Requires:
    python -m pip install pandas scikit-learn
"""

import argparse
from pathlib import Path

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder


SOURCE_COLUMNS = ["origin", "landing_page_id", "contact_month", "contact_weekday"]
REQUIRED_COLUMNS = {
    "mql_id", "first_contact_date", "origin", "landing_page_id", "recorded_closed_won"
}


def metrics_row(name, true, score):
    predicted = (score >= 0.50).astype(int)
    tn, fp, fn, tp = confusion_matrix(true, predicted, labels=[0, 1]).ravel()
    return {
        "model": name,
        "accuracy": round(accuracy_score(true, predicted), 4),
        "balanced_accuracy": round(balanced_accuracy_score(true, predicted), 4),
        "precision": round(precision_score(true, predicted, zero_division=0), 4),
        "recall": round(recall_score(true, predicted, zero_division=0), 4),
        "f1": round(f1_score(true, predicted, zero_division=0), 4),
        "roc_auc": round(roc_auc_score(true, score), 4),
        "average_precision": round(average_precision_score(true, score), 4),
        "true_negative": int(tn),
        "false_positive": int(fp),
        "false_negative": int(fn),
        "true_positive": int(tp),
        "threshold": 0.50,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", default=".")
    parser.add_argument("--output-dir", default=".")
    args = parser.parse_args()

    infile = Path(args.input_dir) / "olist_analytics_all_leads.csv"
    dest = Path(args.output_dir)
    dest.mkdir(parents=True, exist_ok=True)
    if not infile.is_file():
        raise FileNotFoundError(f"Cannot find {infile.resolve()}")
    df = pd.read_csv(infile, dtype={"mql_id": "string"})
    missing = REQUIRED_COLUMNS - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")
    if df["mql_id"].isna().any() or df["mql_id"].duplicated().any():
        raise ValueError("Missing or duplicated mql_id values")

    df["first_contact_date"] = pd.to_datetime(df["first_contact_date"], errors="coerce")
    if df["first_contact_date"].isna().any():
        raise ValueError("Some first_contact_date values are invalid or missing")
    target = pd.to_numeric(df["recorded_closed_won"], errors="coerce")
    if target.isna().any() or not target.isin([0, 1]).all():
        raise ValueError("recorded_closed_won must contain only 0 and 1")
    df["recorded_closed_won"] = target.astype(int)

    # Sort before split so future lead records do not train a past test set.
    df = df.sort_values(["first_contact_date", "mql_id"]).reset_index(drop=True)
    # This is a categorical model; do not use internal lead IDs as predictors.
    for c in ("origin", "landing_page_id"):
        df[c] = df[c].fillna("Missing").astype(str).replace("", "Missing")
    df["contact_month"] = df["first_contact_date"].dt.month.astype(str)
    df["contact_weekday"] = df["first_contact_date"].dt.dayofweek.astype(str)

    n = len(df)
    if n < 100:
        raise ValueError("Expected a reasonably large dataset; fewer than 100 leads found")
    cut = int(n * 0.80)
    train, test = df.iloc[:cut].copy(), df.iloc[cut:].copy()
    y_train = train["recorded_closed_won"]
    y_test = test["recorded_closed_won"]
    if y_train.nunique() != 2 or y_test.nunique() != 2:
        raise ValueError("Chronological train/test split lacks both outcomes in each part")

    preprocessor = lambda: ColumnTransformer(
        [("categorical", OneHotEncoder(handle_unknown="ignore"), SOURCE_COLUMNS)],
        remainder="drop",
    )
    models = {
        "Logistic Regression": Pipeline([
            ("prepare", preprocessor()),
            ("model", LogisticRegression(max_iter=1500, class_weight="balanced", random_state=42)),
        ]),
        "Random Forest": Pipeline([
            ("prepare", preprocessor()),
            ("model", RandomForestClassifier(
                n_estimators=200,
                min_samples_leaf=8,
                class_weight="balanced_subsample",
                random_state=42,
                n_jobs=-1,
            )),
        ]),
    }

    out = test[["mql_id", "first_contact_date", "origin", "landing_page_id", "recorded_closed_won"]].copy()
    rows = []
    print("Olist historical recorded-deal prediction")
    print(f"Full dataset: {n:,} leads; {int(df['recorded_closed_won'].sum()):,} with recorded closed deals")
    print(f"Training: {len(train):,} leads ({y_train.mean():.1%} recorded deals)")
    print(f"Testing:  {len(test):,} leads ({y_test.mean():.1%} recorded deals)")
    print("Data split: earliest 80% train, most recent 20% test")
    print("Inputs: marketing origin, landing page, contact month and weekday")

    for name, model in models.items():
        print(f"\nTraining {name}...")
        model.fit(train[SOURCE_COLUMNS], y_train)
        score = model.predict_proba(test[SOURCE_COLUMNS])[:, 1]
        out[name.lower().replace(" ", "_") + "_score"] = score.round(6)
        r = metrics_row(name, y_test, score)
        rows.append(r)
        print(f"  ROC-AUC: {r['roc_auc']:.3f}")
        print(f"  PR-AUC (average precision): {r['average_precision']:.3f}")
        print(f"  Precision: {r['precision']:.3f} | Recall: {r['recall']:.3f} | F1: {r['f1']:.3f}")

    metric_path = dest / "olist_model_metrics.csv"
    pred_path = dest / "olist_test_predictions.csv"
    pd.DataFrame(rows).to_csv(metric_path, index=False)
    out.to_csv(pred_path, index=False)
    print(f"\nCreated {metric_path}")
    print(f"Created {pred_path}")
    print("Scores from class-weighted models are ranking scores, not calibrated probabilities.")
    print("NOTE: No recorded deal does not prove a lead was lost; newer leads may have had less follow-up time.")


if __name__ == "__main__":
    main()
