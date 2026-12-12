"""Step 5: scenario and sensitivity analysis, expressed as % change vs. the base case.

Scenarios (on the customers the model can score):
- Base case: discounted sign-up fee, ship to everyone
- Higher sign-up fee: about half the acquisition, but customers like the full-price cohorts (fewer non-payers)
- Discounted fee + model: keep the acquisition volume, but hold customers above an FTC-probability threshold

Sensitivity: how the margin gain from the model moves when key assumptions change by ±20%.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

KPIS = ["customers", "revenue", "margin", "aov", "aom", "unpaid_balance", "ltv_m6_total"]


def kpis(d: pd.DataFrame, weight: float = 1.0) -> dict:
    n = len(d) * weight
    return {"customers": n, "revenue": d["aov"].sum() * weight, "margin": d["margin"].sum() * weight,
            "aov": d["aov"].mean(), "aom": d["margin"].mean(),
            "unpaid_balance": d["outstanding_balance"].sum() * weight, "ltv_m6_total": d["ltv_m6"].sum() * weight}


def scenario_table(scored: pd.DataFrame, thresholds=(0.7, 0.6, 0.5, 0.4, 0.3), fee_volume: float = 0.5) -> pd.DataFrame:
    promo = scored["cohort_month"].dt.month <= 5          # discounted-fee cohorts in the synthetic data
    base_pop = scored[promo]
    rows = {"Base: discounted fee, ship all": kpis(base_pop)}
    # higher fee: volume x fee_volume, customer mix of the full-price cohorts
    full_price = scored[~promo]
    rows[f"Higher fee ({fee_volume:.0%} of volume)"] = kpis(full_price, weight=len(base_pop) * fee_volume / len(full_price))
    for t in thresholds:
        rows[f"Discounted fee + hold p ≥ {t:.0%}"] = kpis(base_pop[base_pop["ftc_probability"] < t])
    table = pd.DataFrame(rows).T[KPIS]
    pct = table.div(table.iloc[0]).sub(1)
    return table, pct


def margin_gain(scored: pd.DataFrame, threshold: float, prevalence: float = 1.0, loss: float = 1.0, good: float = 1.0) -> float:
    """Margin gained by holding customers above the threshold, under adjusted assumptions.

    prevalence: weight on fail-to-charge customers (more or fewer of them)
    loss:       how much a fail-to-charge customer costs (goods not returned, logistics)
    good:       margin of a paying customer
    """
    ftc = scored["ftc"] == 1
    w = np.where(ftc, prevalence, 1.0)
    m = np.where(ftc, scored["margin"] * loss, scored["margin"] * good)
    held = scored["ftc_probability"] >= threshold
    return float(-(w * m)[held].sum())


def sensitivity(scored: pd.DataFrame, threshold: float, change: float = 0.2) -> pd.DataFrame:
    base = margin_gain(scored, threshold)
    rows = []
    for name, arg in [("Share of non-payers", "prevalence"), ("Loss per non-payer", "loss"), ("Margin per paying customer", "good")]:
        lo = margin_gain(scored, threshold, **{arg: 1 - change})
        hi = margin_gain(scored, threshold, **{arg: 1 + change})
        rows.append({"assumption": name, f"-{change:.0%}": lo, "base": base, f"+{change:.0%}": hi})
    return pd.DataFrame(rows).set_index("assumption")


def threshold_grid(scored: pd.DataFrame, thresholds=(0.3, 0.4, 0.5, 0.6, 0.7), prevalences=(0.8, 0.9, 1.0, 1.1, 1.2)) -> pd.DataFrame:
    """Margin gain for each threshold (columns) and non-payer share (rows): where does the best threshold move?"""
    return pd.DataFrame({f"p ≥ {t:.0%}": [margin_gain(scored, t, prevalence=p) for p in prevalences] for t in thresholds},
                        index=[f"{p - 1:+.0%} non-payers" if p != 1 else "base" for p in prevalences])
