"""The two trade-offs behind every decision in this project.

1. Coverage vs. accuracy (choosing the feature set)
   More bureau fields make the model more accurate, but a model can only score customers who have every field it
   uses. V1 (internal data) scores everyone; V5 (internal + all bureau fields) scores about half. A cascade removes
   most of the dilemma: use the richest model a customer has data for, and fall back to the internal-data model.

2. Better average KPIs vs. less total cash (choosing the threshold)
   Holding more risky customers raises AOV and margin per customer, because the weakest customers are gone. But
   every held customer who would have paid takes revenue with them. Past a point, each $1 of AOV gained costs a lot
   of total revenue and margin.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from fraud.models import out_of_fold_scores


def coverage_accuracy(cmp: pd.DataFrame) -> pd.DataFrame:
    """Best model (by AUC) for each feature set, with the share of customers it can score."""
    best = cmp.loc[cmp.groupby("features")["auc"].idxmax()]
    return best.set_index("features")[["model", "coverage", "accuracy", "auc", "precision", "recall"]]


def cascade_scores(df: pd.DataFrame, rich: str = "V5", fallback: str = "V1", model: str = "xgboost") -> pd.DataFrame:
    """Score with the rich model where the customer has every field, otherwise with the fallback model."""
    r = out_of_fold_scores(df, rich, model)[["customer_id", "ftc_probability"]]
    f = out_of_fold_scores(df, fallback, model)
    out = f.drop(columns="ftc_probability").merge(r, on="customer_id", how="left")
    out["scored_by"] = np.where(out["ftc_probability"].notna(), rich, fallback)
    fallback_p = out["customer_id"].map(f.set_index("customer_id")["ftc_probability"])
    out["ftc_probability"] = out["ftc_probability"].fillna(fallback_p)
    return out


def cascade_summary(df: pd.DataFrame, cascade: pd.DataFrame, rich_only: pd.DataFrame) -> pd.DataFrame:
    rows = {
        "Rich model only (V5)": (len(rich_only) / len(df), roc_auc_score(rich_only["ftc"], rich_only["ftc_probability"])),
        "Cascade (V5, else V1)": (len(cascade) / len(df), roc_auc_score(cascade["ftc"], cascade["ftc_probability"])),
    }
    return pd.DataFrame(rows, index=["coverage", "auc"]).T


def kpi_vs_cash(scored: pd.DataFrame, thresholds=(1.01, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3)) -> pd.DataFrame:
    """Per-customer KPIs and totals when customers at or above each threshold are not shipped."""
    rows = []
    for t in thresholds:
        kept = scored[scored["ftc_probability"] < t]
        rows.append({"policy": "ship everyone" if t > 1 else f"hold p ≥ {t:.0%}", "threshold": t,
                     "customers": len(kept), "aov": kept["aov"].mean(), "margin_per_customer": kept["margin"].mean(),
                     "revenue": kept["aov"].sum(), "margin": kept["margin"].sum()})
    out = pd.DataFrame(rows).set_index("policy")
    base = out.iloc[0]
    out["aov_gain"] = out["aov"] - base["aov"]
    out["revenue_lost"] = base["revenue"] - out["revenue"]
    out["revenue_lost_per_1_aov"] = np.where(out["aov_gain"] > 0, out["revenue_lost"] / out["aov_gain"], np.nan)
    return out
