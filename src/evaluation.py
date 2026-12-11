import numpy as np
import pandas as pd
from sklearn.metrics import (
    roc_auc_score, accuracy_score, precision_score, recall_score,
    f1_score, log_loss, brier_score_loss, precision_recall_curve
)
from sklearn.model_selection import StratifiedKFold, cross_val_score

def evaluate_classifier(name, model, x_data, y_data, threshold=0.50):

    probabilities = model.predict_proba(x_data)[:, 1]
    predictions = (probabilities >= threshold).astype(int)

    return {
        "model": name,
        "threshold": threshold,
        "roc_auc": roc_auc_score(y_data, probabilities),
        "accuracy": accuracy_score(y_data, predictions),
        "precision": precision_score(
            y_data, predictions, zero_division=0
        ),
        "recall": recall_score(y_data, predictions),
        "f1": f1_score(y_data, predictions),
        "log_loss": log_loss(y_data, probabilities),
        "brier_score": brier_score_loss(y_data, probabilities)
    }

def optimize_threshold(model, x_val, y_val):
    probabilities = model.predict_proba(x_val)[:, 1]
    precision, recall, thresholds = precision_recall_curve(y_val, probabilities)
    precision, recall = precision[:-1], recall[:-1]
    f1_scores = np.divide(
        2 * precision * recall, precision + recall,
        out=np.zeros_like(precision), where=(precision + recall) != 0
    )
    return float(thresholds[np.argmax(f1_scores)])


def evaluate_cv(model, x_fit, y_fit):
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    return cross_val_score(model, x_fit, y_fit, cv=cv,
                           scoring="roc_auc", n_jobs=1, error_score="raise")
