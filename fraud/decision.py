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


def cost_matrix(scored: pd.DataFrame) -> pd.DataFrame:
    """Average value per customer behind each decision: what a hold saves on a non-payer, what it costs on a payer."""
    g = scored.groupby("ftc").agg(aov=("aov", "mean"), margin=("margin", "mean"), ltv_m6=("ltv_m6", "mean"))
    g.index = g.index.map({0: "pays", 1: "fails to pay"})
    return g


def break_even_probability(scored: pd.DataFrame) -> float:
    """Hold a customer when p x loss avoided > (1 - p) x margin given up, i.e. p > margin / (margin + loss).
    Uses first-box margin only; adding the paying customer's future margin pushes the threshold up."""
    m = cost_matrix(scored)
    good, loss = m.loc["pays", "margin"], -m.loc["fails to pay", "margin"]
    return float(good / (good + loss))


def action_ladder(scored: pd.DataFrame, check_from: float = 0.4, block_from: float = 0.8,
                  edges=np.round(np.arange(0, 1.01, 0.1), 1)) -> pd.DataFrame:
    """For each 10-point band of FTC probability: how many customers, how many are actually good, and the action."""
    band = pd.cut(scored["ftc_probability"], edges, include_lowest=True, right=False)
    g = scored.groupby(band, observed=False).agg(customers=("ftc", "size"), ftc_rate=("ftc", "mean"))
    g["share"] = g["customers"] / len(scored)
    g["good_customers_share"] = scored.assign(b=band).query("ftc == 0").groupby("b", observed=False).size() / len(scored)
    lower = np.array([iv.left for iv in g.index])
    g["action"] = np.select([lower < check_from, lower < block_from], ["ship", "extra payment check"], "don't ship")
    return g
