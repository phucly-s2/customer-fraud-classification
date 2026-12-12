"""Step 2: compare five classifiers on five feature sets.

V1  internal data only (cohort, age, region, card)          -> covers every customer
V2  bureau core (segment, credit card, credit risk, income)  -> customers matched by the bureau
V3  V2 + online shopper
V4  V3 + apparel spend range                                 -> fewest customers (spend is often empty)
V5  internal + all bureau fields
More features usually means a better model but fewer customers it can be applied to, so coverage is reported too.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import precision_score, recall_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

INTERNAL_NUM = ["age", "nb_card_tries", "payment_risk_score", "cohort_index"]
INTERNAL_CAT = ["region", "card_type"]
FEATURE_SETS = {
    "V1": (INTERNAL_NUM, INTERNAL_CAT),
    "V2": (["has_credit_card", "credit_risk_score", "income_range"], ["household_segment"]),
    "V3": (["has_credit_card", "credit_risk_score", "income_range", "online_frequent_shopper"], ["household_segment"]),
    "V4": (["has_credit_card", "credit_risk_score", "income_range", "online_frequent_shopper", "spend_range_apparel"], ["household_segment"]),
    "V5": (INTERNAL_NUM + ["has_credit_card", "credit_risk_score", "income_range", "online_frequent_shopper", "spend_range_apparel"],
           INTERNAL_CAT + ["household_segment"]),
}


def make_models(seed: int = 0) -> dict:
    return {
        "logistic_regression": LogisticRegression(max_iter=2000),
        "knn": KNeighborsClassifier(n_neighbors=50),
        "decision_tree": DecisionTreeClassifier(max_depth=5, min_samples_leaf=200, random_state=seed),
        "random_forest": RandomForestClassifier(n_estimators=200, min_samples_leaf=50, n_jobs=-1, random_state=seed),
        "xgboost": XGBClassifier(n_estimators=300, max_depth=4, learning_rate=0.05, subsample=0.8,
                                 colsample_bytree=0.8, eval_metric="logloss", random_state=seed, n_jobs=2),
    }


def prepare(df: pd.DataFrame) -> pd.DataFrame:
    d = df.copy()
    d["cohort_index"] = (d["cohort_month"].dt.year - 2023) * 12 + d["cohort_month"].dt.month
    return d


def dataset(df: pd.DataFrame, version: str):
    num, cat = FEATURE_SETS[version]
    d = prepare(df).dropna(subset=num + cat)            # a model can only score customers with all its fields
    return d, num, cat


def pipeline(model, num, cat) -> Pipeline:
    pre = ColumnTransformer([("num", StandardScaler(), num),
                             ("cat", OneHotEncoder(handle_unknown="ignore"), cat)])
    return Pipeline([("pre", pre), ("model", model)])


def compare(df: pd.DataFrame, folds: int = 5, seed: int = 0) -> pd.DataFrame:
    """Cross-validated accuracy (mean ± std), AUC, precision and recall at 0.5, and coverage."""
    rows = []
    cv = StratifiedKFold(folds, shuffle=True, random_state=seed)
    for version in FEATURE_SETS:
        d, num, cat = dataset(df, version)
        X, y = d[num + cat], d["ftc"].to_numpy()
        for name, model in make_models(seed).items():
            proba = cross_val_predict(pipeline(model, num, cat), X, y, cv=cv, method="predict_proba")[:, 1]
            pred = (proba >= 0.5).astype(int)
            fold_acc = [np.mean(pred[test] == y[test]) for _, test in cv.split(X, y)]
            rows.append({"features": version, "model": name, "coverage": len(d) / len(df),
                         "accuracy": np.mean(fold_acc), "accuracy_std": np.std(fold_acc),
                         "auc": roc_auc_score(y, proba),
                         "precision": precision_score(y, pred, zero_division=0), "recall": recall_score(y, pred)})
    return pd.DataFrame(rows)


def out_of_fold_scores(df: pd.DataFrame, version: str = "V5", model: str = "xgboost", seed: int = 0) -> pd.DataFrame:
    """FTC probability for every customer the model covers, each predicted by a model that did not see them."""
    d, num, cat = dataset(df, version)
    cv = StratifiedKFold(5, shuffle=True, random_state=seed)
    d = d.copy()
    d["ftc_probability"] = cross_val_predict(pipeline(make_models(seed)[model], num, cat), d[num + cat], d["ftc"],
                                             cv=cv, method="predict_proba")[:, 1]
    return d
