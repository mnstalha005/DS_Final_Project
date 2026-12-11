import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from .data_preparation import load_training_data, prepare_data
from .modeling import train_models
from .evaluation import evaluate_classifier, evaluate_cv, optimize_threshold


def run(data_dir, reports_dir):
    splits = prepare_data(load_training_data(data_dir))
    x_fit, y_fit = splits["fit"]
    x_val, y_val = splits["val"]
    x_test, y_test = splits["test"]

    models, best_c, ridge_summary = train_models(x_fit, y_fit, x_val, y_val)
    configs = {
        "Vanilla Logistic Regression": "Weak penalty, C=1000, unweighted",
        "L2 Logistic Regression": f"L2, C={best_c}, balanced",
        "L1 Logistic Regression": "L1, C=0.01, balanced",
        "Decision Tree": "Entropy, depth=5, min_leaf=100, balanced",
        "Random Forest": "100 trees, entropy, depth=12, min_leaf=50, balanced"
    }

    # finalize model configurations and thresholds before test evaluation
    cv_scores = {}
    thresholds = {}
    for name, model in models.items():
        print(f"Cross-validating {name}...", flush=True)
        cv_scores[name] = evaluate_cv(model, x_fit, y_fit)
        thresholds[name] = optimize_threshold(model, x_val, y_val)

    results = []
    for name, model in models.items():
        default = evaluate_classifier(name, model, x_test, y_test, 0.50)
        tuned = evaluate_classifier(name, model, x_test, y_test, thresholds[name])
        scores = cv_scores[name]
        results.append({
            "model": name,
            "configuration": configs[name],
            "cv_roc_auc_mean": scores.mean(),
            "cv_roc_auc_std": scores.std(),
            "test_roc_auc": default["roc_auc"],
            "default_threshold": 0.50,
            "tuned_threshold": thresholds[name],
            "default_precision": default["precision"],
            "tuned_precision": tuned["precision"],
            "default_recall": default["recall"],
            "tuned_recall": tuned["recall"],
            "default_f1": default["f1"],
            "tuned_f1": tuned["f1"],
            "log_loss": default["log_loss"],
            "brier_score": default["brier_score"]
        })

    leaderboard = pd.DataFrame(results).sort_values(
        "cv_roc_auc_mean", ascending=False
    ).reset_index(drop=True)
    leaderboard.insert(0, "rank", range(1, len(leaderboard) + 1))

    reports_dir = Path(reports_dir)
    reports_dir.mkdir(parents=True, exist_ok=True)
    leaderboard.to_csv(reports_dir / "model_leaderboard.csv", index=False)
    ridge_summary.to_csv(reports_dir / "ridge_tuning.csv", index=False)
    print(leaderboard.round(4).to_string(index=False))
    print("Selected model:", leaderboard.iloc[0]["model"])
    return leaderboard


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description="Train and evaluate the five project classifiers.")
    parser.add_argument("--data-dir", type=Path, default=root / "data")
    parser.add_argument("--reports-dir", type=Path, default=root / "reports" / "script_run")
    args = parser.parse_args()
    run(args.data_dir, args.reports_dir)
