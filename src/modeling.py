import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score

from .preprocessing import build_preprocessor


def vanilla_logistic():
    return Pipeline([
        ("preprocessor", build_preprocessor(scale=True)),
        ("model", LogisticRegression(
            C=1000,
            solver="lbfgs",
            max_iter=1000,
            random_state=42
        ))
    ])


def ridge_logistic(c):
    return Pipeline([
        ("preprocessor", build_preprocessor(scale=True)),
        ("model", LogisticRegression(
            C=c,
            solver="lbfgs",
            class_weight="balanced",
            max_iter=1000,
            random_state=42
        ))
    ])


def lasso_logistic():
    return Pipeline([
        ("preprocessor", build_preprocessor(scale=True)),
        ("model", LogisticRegression(
            l1_ratio=1.0,
            C=0.01,
            solver="liblinear",
            class_weight="balanced",
            max_iter=1000,
            random_state=42
        ))
    ])


def decision_tree():
    return Pipeline([
        ("preprocessor", build_preprocessor(scale=False)),
        ("model", DecisionTreeClassifier(
            criterion="entropy",
            max_depth=5,
            min_samples_leaf=100,
            class_weight="balanced",
            random_state=42
        ))
    ])


def random_forest():
    return Pipeline([
        ("preprocessor", build_preprocessor(scale=False)),
        ("model", RandomForestClassifier(
            n_estimators=100,
            criterion="entropy",
            max_depth=12,
            min_samples_leaf=50,
            max_features="sqrt",
            class_weight="balanced",
            bootstrap=True,
            random_state=42,
            n_jobs=2
        ))
    ])


def tune_ridge(x_fit, y_fit, x_val, y_val):
    candidates = {}
    results = []
    for c in [0.01, 0.1, 1.0]:
        model = ridge_logistic(c)
        model.fit(x_fit, y_fit)
        probabilities = model.predict_proba(x_val)[:, 1]
        candidates[c] = model
        results.append({
            "c": c,
            "roc_auc": roc_auc_score(y_val, probabilities),
            "coefficient_norm": np.linalg.norm(model.named_steps["model"].coef_[0])
        })
    summary = pd.DataFrame(results)
    best_c = float(summary.loc[summary["roc_auc"].idxmax(), "c"])
    return candidates[best_c], best_c, summary


def train_models(x_fit, y_fit, x_val, y_val):
    models = {"Vanilla Logistic Regression": vanilla_logistic()}
    models["Vanilla Logistic Regression"].fit(x_fit, y_fit)
    ridge, best_c, ridge_summary = tune_ridge(x_fit, y_fit, x_val, y_val)
    models["L2 Logistic Regression"] = ridge
    for name, factory in [
        ("L1 Logistic Regression", lasso_logistic),
        ("Decision Tree", decision_tree),
        ("Random Forest", random_forest)
    ]:
        print(f"Training {name}...", flush=True)
        models[name] = factory().fit(x_fit, y_fit)
    return models, best_c, ridge_summary
