"""Step 1: is the third-party data usable and informative? Data quality, then correlation with FTC, AOV and LTV."""
from __future__ import annotations

import pandas as pd

BUREAU = ["household_segment", "has_credit_card", "credit_risk_score", "income_range",
          "spend_range_apparel", "online_frequent_shopper"]
INTERNAL = ["age", "nb_card_tries", "payment_risk_score"]


def null_share(df: pd.DataFrame) -> pd.Series:
    """Share of missing values for each bureau field (non-matched customers included)."""
    return df[BUREAU].isna().mean().sort_values()


def encode(df: pd.DataFrame) -> pd.DataFrame:
    d = df.copy()
    d["household_segment"] = d["household_segment"].map({s: i for i, s in enumerate("ABCDEFGHIJK")})
    return d


def correlations(df: pd.DataFrame) -> pd.DataFrame:
    """Spearman correlation of each feature with FTC, AOV and 6-month LTV (rank-based: works for ordinal codes)."""
    d = encode(df)
    out = {}
    for target in ["ftc", "aov", "ltv_m6"]:
        out[target] = d[BUREAU + INTERNAL].corrwith(d[target], method="spearman")
    return pd.DataFrame(out).sort_values("ftc")


def ftc_rate_by(df: pd.DataFrame, col: str, bins: int | None = None) -> pd.DataFrame:
    s = pd.qcut(df[col], bins, duplicates="drop") if bins else df[col]
    return df.groupby(s, observed=True).agg(customers=("ftc", "size"), ftc_rate=("ftc", "mean"),
                                            aov=("aov", "mean"), ltv_m6=("ltv_m6", "mean"))
