"""Step 3: turn probabilities into a decision. The threshold is chosen on money, not on accuracy.

Not shipping a box to a good customer loses their margin; shipping to a fail-to-charge customer loses product
and logistics cost. Each threshold is scored on the margin the business would actually keep.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def label(scored: pd.DataFrame, threshold: float) -> pd.Series:
    pred = scored["ftc_probability"] >= threshold
    actual = scored["ftc"] == 1
    return np.select([~pred & ~actual, ~pred & actual, pred & actual, pred & ~actual],
                     ["TN (ship, pays)", "FN (ship, fails)", "TP (hold, would fail)", "FP (hold, would pay)"], default="")


def outcome_table(scored: pd.DataFrame, threshold: float) -> pd.DataFrame:
    """Customers, AOV, margin and unpaid balance in each cell of the confusion matrix."""
    d = scored.assign(cell=label(scored, threshold))
    return d.groupby("cell").agg(customers=("ftc", "size"), aov=("aov", "sum"), margin=("margin", "sum"),
                                 ltv_m6=("ltv_m6", "sum"), outstanding=("outstanding_balance", "sum"))


def threshold_sweep(scored: pd.DataFrame, thresholds=np.round(np.arange(0.1, 0.95, 0.05), 2)) -> pd.DataFrame:
    """Margin kept if customers at or above each threshold are not shipped (vs. shipping everyone)."""
    rows = []
    base = scored["margin"].sum()
    for t in thresholds:
        hold = scored["ftc_probability"] >= t
        kept = scored.loc[~hold, "margin"].sum()
        tp = (hold & (scored["ftc"] == 1)).sum()
        rows.append({"threshold": t, "held_share": hold.mean(),
                     "precision": tp / hold.sum() if hold.sum() else np.nan,
                     "recall": tp / (scored["ftc"] == 1).sum(),
                     "margin_vs_ship_all": kept - base,
                     "revenue_kept": scored.loc[~hold, "aov"].sum(),
                     "unpaid_balance": scored.loc[~hold, "outstanding_balance"].sum()})
    return pd.DataFrame(rows)


def action_bands(scored: pd.DataFrame, check_from: float, block_from: float) -> pd.DataFrame:
    """Three-way policy: ship / extra payment check / don't ship, with each band's real FTC rate."""
    p = scored["ftc_probability"]
    action = np.select([p < check_from, p < block_from], ["ship", "extra check"], "don't ship")
    return scored.assign(action=action).groupby("action").agg(
        customers=("ftc", "size"), share=("ftc", lambda s: len(s) / len(scored)), ftc_rate=("ftc", "mean"),
        avg_margin=("margin", "mean"))
