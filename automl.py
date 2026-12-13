"""AutoML by hand: search preprocessing and model pipelines, keep the best.

Deliberately explicit. TPOT can be dropped in, but a checked search space is
easier to read, reproduce, and test than a genetic search on 1,200 rows.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, f1_score, precision_score, recall_score, roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler, StandardScaler

FEATURES = ["recency_months", "frequency", "monetary_cc", "time_months"]
TARGET = "donated_march_2007"


def candidates() -> list[dict]:
    out: list[dict] = []
    for scaler_name, scaler in [("standard", StandardScaler()), ("minmax", MinMaxScaler())]:
        out.append({"name": f"logistic-{scaler_name}", "pipeline": Pipeline([
            ("scale", scaler),
            ("model", LogisticRegression(max_iter=1000, C=1.0)),
        ])})
        out.append({"name": f"forest-{scaler_name}", "pipeline": Pipeline([
            ("scale", scaler),
            ("model", RandomForestClassifier(n_estimators=120, max_depth=6,
                                             random_state=7, n_jobs=1)),
        ])})
    out.append({"name": "hist-gradient", "pipeline": Pipeline([
        ("model", HistGradientBoostingClassifier(max_depth=3, max_iter=120,
                                                 learning_rate=0.08, random_state=7)),
    ])})
    return out


def choose_threshold(y_true, probabilities, target_recall: float = 0.70) -> float:
    """Lowest-cost threshold that still catches target_recall of donors."""
    best = 0.5
    for threshold in [i / 100 for i in range(5, 96)]:
        predicted = probabilities >= threshold
        if recall_score(y_true, predicted, zero_division=0) >= target_recall:
            best = threshold
    return round(best, 2)


def search(frame: pd.DataFrame, seed: int = 7) -> dict:
    x_train, x_test, y_train, y_test = train_test_split(
        frame[FEATURES], frame[TARGET], test_size=0.25, random_state=seed, stratify=frame[TARGET]
    )
    cv = StratifiedKFold(n_splits=4, shuffle=True, random_state=seed)
    trials = []
    for candidate in candidates():
        scores = cross_val_score(candidate["pipeline"], x_train, y_train, cv=cv, scoring="roc_auc")
        trials.append({"name": candidate["name"], "cv_auc_mean": round(scores.mean(), 4),
                       "cv_auc_std": round(scores.std(), 4)})
    best_trial = max(trials, key=lambda t: t["cv_auc_mean"])
    best = next(c for c in candidates() if c["name"] == best_trial["name"])
    best["pipeline"].fit(x_train, y_train)

    probabilities = best["pipeline"].predict_proba(x_test)[:, 1]
    threshold = choose_threshold(y_test, probabilities)
    predicted = probabilities >= threshold
    metrics = {
        "rows": int(len(frame)),
        "positive_rate": round(float(frame[TARGET].mean()), 4),
        "search_space": len(trials),
        "trials": sorted(trials, key=lambda t: -t["cv_auc_mean"]),
        "chosen": best_trial["name"],
        "holdout": {
            "roc_auc": round(float(roc_auc_score(y_test, probabilities)), 4),
            "accuracy": round(float(accuracy_score(y_test, predicted)), 4),
            "precision": round(float(precision_score(y_test, predicted, zero_division=0)), 4),
            "recall": round(float(recall_score(y_test, predicted, zero_division=0)), 4),
            "f1": round(float(f1_score(y_test, predicted, zero_division=0)), 4),
            "threshold": threshold,
        },
        "test_rows": int(len(y_test)),
    }
    return {"metrics": metrics, "model": best["pipeline"], "threshold": threshold}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/blood_donations.csv")
    parser.add_argument("--out", default="reports")
    parser.add_argument("--model", default="reports/model.joblib")
    args = parser.parse_args()
    result = search(pd.read_csv(args.data))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "metrics.json").write_text(json.dumps(result["metrics"], indent=2), encoding="utf-8")
    joblib.dump(result["model"], args.model)
    print(json.dumps(result["metrics"]["holdout"], indent=2))
    print(f"best pipeline: {result['metrics']['chosen']}")


if __name__ == "__main__":
    main()
