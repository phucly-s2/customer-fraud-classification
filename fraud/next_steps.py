"""Step 4: use the score beyond yes/no.

a) Simple rules with a decision tree (what an ops team can apply without the model)
b) Pre-authorisation: place a card hold before shipping, only for risky customers
c) Customer Quality Score (CQS): 4 clusters from FTC probability + payment checks + income/spend,
   then a box-composition simulation per cluster
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.tree import DecisionTreeClassifier


def tree_rules(df: pd.DataFrame, features: list[str], depth: int = 2) -> pd.DataFrame:
    """Fit a shallow tree and list each leaf as a readable rule with its share of customers and FTC rate."""
    d = df.dropna(subset=features)
    tree = DecisionTreeClassifier(max_depth=depth, min_samples_leaf=500, random_state=0).fit(d[features], d["ftc"])
    t = tree.tree_
    rows = []

    def walk(node, conds):
        if t.children_left[node] == -1:
            leaf = tree.apply(d[features]) == node
            rows.append({"rule": " and ".join(conds) or "all", "share": leaf.mean(), "ftc_rate": d.loc[leaf, "ftc"].mean()})
            return
        f, thr = features[t.feature[node]], t.threshold[node]
        walk(t.children_left[node], conds + [f"{f} <= {thr:.1f}"])
        walk(t.children_right[node], conds + [f"{f} > {thr:.1f}"])

    walk(0, [])
    return pd.DataFrame(rows).sort_values("ftc_rate", ascending=False).reset_index(drop=True)


def preauth_simulation(scored: pd.DataFrame, thresholds=(0.0, 0.3, 0.4, 0.5, 1.01)) -> pd.DataFrame:
    """Pre-authorise customers above the threshold; a failed hold means no box is shipped.

    0.0 = pre-authorise everyone, 1.01 = no one. Pre-auth catches part of the fail-to-charge customers, but a hold
    also adds friction, assumed to make 3% of good customers abandon.
    """
    rows = []
    rng = np.random.default_rng(0)
    abandon = rng.random(len(scored)) < 0.03
    for t in thresholds:
        checked = scored["ftc_probability"] >= t
        blocked = checked & (scored["can_pass_preauth"] == 0)
        lost_good = checked & abandon & (scored["ftc"] == 0)
        ship = ~blocked & ~lost_good
        rows.append({"preauth_from": "everyone" if t == 0 else ("no one" if t > 1 else f"p ≥ {t:.0%}"),
                     "checked_share": checked.mean(),
                     "ftc_rate_shipped": scored.loc[ship, "ftc"].mean(),
                     "margin": scored.loc[ship, "margin"].sum(),
                     "unpaid_balance": scored.loc[ship, "outstanding_balance"].sum()})
    out = pd.DataFrame(rows)
    out["margin_vs_no_preauth"] = out["margin"] - out.loc[out["preauth_from"] == "no one", "margin"].iloc[0]
    return out


def customer_quality_score(scored: pd.DataFrame) -> pd.Series:
    """Q1 (best) to Q4 (riskiest).

    Q1: low FTC probability, passes payment checks, high income or spend
    Q2: low FTC probability and passes payment checks
    Q3: medium FTC probability, or fails a payment check
    Q4: high FTC probability
    """
    p = scored["ftc_probability"]
    passes = (scored["nb_card_tries"] == 0) & (scored["payment_risk_score"] < 40)
    rich = (scored["income_range"] >= 7) | (scored["spend_range_apparel"] >= 5)
    return pd.Series(np.select([(p <= 0.15) & passes & rich, (p <= 0.25) & passes, p <= 0.45], ["Q1", "Q2", "Q3"], "Q4"),
                     index=scored.index)


def cluster_kpis(scored: pd.DataFrame) -> pd.DataFrame:
    s = scored.assign(cqs=customer_quality_score(scored))
    return s.groupby("cqs").agg(customers=("ftc", "size"), share=("ftc", lambda x: len(x) / len(s)),
                                ftc_rate=("ftc", "mean"), aov=("aov", "mean"), margin=("margin", "mean"),
                                ltv_m6=("ltv_m6", "mean"))


# Assumptions for the box-composition simulation (illustrative, per cluster)
PRICE = {"low": 32.0, "mid": 45.0, "high": 58.0}
KEEP = {  # probability a paying customer keeps a product, by cluster and price level
    "Q1": {"low": 0.40, "mid": 0.41, "high": 0.38},
    "Q2": {"low": 0.40, "mid": 0.38, "high": 0.32},
    "Q3": {"low": 0.40, "mid": 0.34, "high": 0.26},
    "Q4": {"low": 0.44, "mid": 0.33, "high": 0.22},
}
COLLECTION = {"Q1": 0.97, "Q2": 0.90, "Q3": 0.75, "Q4": 0.45}   # share of customers who pay
UNIT_COST, LOGISTICS_PER_ITEM = 0.25, 2.5        # product cost as % of price; logistics per item sent
NONPAYER_KEEPS = 0.6                              # share of items a non-paying customer never returns


def box_scenarios(cluster: str, sizes=(5, 6, 7, 8)) -> pd.DataFrame:
    """Expected AOV and margin for every mix of low/mid/high price products, for one cluster."""
    rows = []
    for n in sizes:
        for hi in range(0, 4):
            for mid in range(0, n - hi + 1):
                low = n - hi - mid
                mix = {"low": low, "mid": mid, "high": hi}
                kept_value = sum(c * PRICE[k] * KEEP[cluster][k] for k, c in mix.items())
                kept_cost = sum(c * PRICE[k] * KEEP[cluster][k] * UNIT_COST for k, c in mix.items())
                pay = COLLECTION[cluster]
                aov = kept_value * pay
                lost_goods = (1 - pay) * sum(c * PRICE[k] * NONPAYER_KEEPS * UNIT_COST for k, c in mix.items())
                margin = aov - kept_cost * pay - lost_goods - n * LOGISTICS_PER_ITEM
                rows.append({"cluster": cluster, "items": n, "low": low, "mid": mid, "high": hi,
                             "box_value": sum(c * PRICE[k] for k, c in mix.items()),
                             "expected_aov": aov, "expected_margin": margin})
    return pd.DataFrame(rows)


def best_box_per_cluster() -> pd.DataFrame:
    best = []
    for c in KEEP:
        s = box_scenarios(c)
        base = s[(s["items"] == 7) & (s["low"] == 3) & (s["mid"] == 4) & (s["high"] == 0)].iloc[0]
        top = s.sort_values("expected_margin", ascending=False).iloc[0]
        best.append({"cluster": c, "base_box": "7 items: 3 low / 4 mid", "base_margin": base["expected_margin"],
                     "best_box": f"{int(top['items'])} items: {int(top['low'])} low / {int(top['mid'])} mid / {int(top['high'])} high",
                     "best_margin": top["expected_margin"], "uplift": top["expected_margin"] / base["expected_margin"] - 1})
    return pd.DataFrame(best)


ROLLOUT = [
    ("Shadow", "Score every new customer but don't act; compare predictions with what actually happens."),
    ("Experiment", "A/B test: the policy on a random share of new customers, everyone else shipped as usual."),
    ("Scale", "Roll out to all customers if the test group's margin per customer wins; keep a small hold-out."),
    ("Check & balance", "Monthly: precision, recall, FTC rate per band and threshold review; retrain on drift."),
]


def ab_test_size(scored: pd.DataFrame, threshold: float, alpha: float = 0.05, power: float = 0.8) -> dict:
    """Customers needed per arm to detect the policy's uplift in margin per customer (two-sided z-test)."""
    from scipy.stats import norm
    held = scored["ftc_probability"] >= threshold
    control = scored["margin"]
    treated = scored["margin"].where(~held, 0.0)        # held customers: no box, no margin, no loss
    delta = treated.mean() - control.mean()
    sd = np.sqrt((control.var() + treated.var()) / 2)
    n = 2 * ((norm.ppf(1 - alpha / 2) + norm.ppf(power)) * sd / delta) ** 2 if delta else np.inf
    return {"uplift_per_customer": delta, "sd": sd, "n_per_arm": int(np.ceil(n))}
