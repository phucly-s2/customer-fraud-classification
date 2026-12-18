"""Step 0 and step 6: the go / no-go review of third-party bureau data.

Before (and again after) paying for bureau data, the same three questions decide whether it is worth it:

1. Data quality      - Are the important fields filled? Does the bureau agree with what we already know
                       (our own payment-risk score)?
2. Prediction        - Is the signal still there on newer customers, not just in the test period?
                       Is the population we want to act on (fail-to-charge customers) large enough to matter?
3. Cost-benefit      - Does the margin the model saves pay for the data? Stand-alone price vs. bundled price.

Each criterion gets a pass / fail against an explicit limit, so the decision is written down before the numbers come
in. Prices and limits below are illustrative placeholders, not real contract terms.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from fraud.explore import BUREAU, encode

IMPORTANT = ["credit_risk_score", "income_range"]           # fields the model relies on most
SECONDARY = ["spend_range_apparel", "online_frequent_shopper"]


@dataclass
class Limits:
    """Pass marks, agreed before looking at the results (illustrative)."""
    max_null_important: float = 0.05     # share missing among matched customers
    min_validation_corr: float = 0.20    # |correlation| of bureau credit risk with our own payment-risk score
    min_signal_kept: float = 0.70        # later-period correlation / test-period correlation
    min_ftc_prevented: float = 0.30      # share of fail-to-charge customers the policy stops
    max_mistake_cost: float = 0.80       # margin lost on good customers held / margin saved on FTC caught
    min_roi: float = 2.0                 # margin saved / data cost


@dataclass
class Prices:
    """Bureau cost per customer looked up (placeholders A and B, illustrative values)."""
    standalone: float = 0.60             # A: bought on its own
    bundled: float = 0.25                # B: bundled with another data service already paid for


def data_quality(df: pd.DataFrame) -> dict:
    matched = df[df["bureau_matched"] == 1]
    nulls = matched[BUREAU].isna().mean()
    validation = df[["credit_risk_score", "payment_risk_score"]].corr(method="spearman").iloc[0, 1]
    return {"match_rate": df["bureau_matched"].mean(),
            "null_important": nulls[IMPORTANT].max(), "null_secondary": nulls[SECONDARY].max(),
            "validation_corr": validation}


def signal_stability(test: pd.DataFrame, later: pd.DataFrame, fields=IMPORTANT + ["household_segment"]) -> pd.DataFrame:
    """Correlation of each bureau field with FTC in the test period vs. a later period."""
    a, b = encode(test), encode(later)
    out = pd.DataFrame({"test_period": a[fields].corrwith(a["ftc"], method="spearman"),
                        "later_period": b[fields].corrwith(b["ftc"], method="spearman")})
    out["kept"] = out["later_period"] / out["test_period"]
    return out


def prevention(scored: pd.DataFrame, threshold: float) -> dict:
    """How much of the problem the policy removes, and what it costs in good customers turned away."""
    held = scored["ftc_probability"] >= threshold
    ftc = scored["ftc"] == 1
    tp, fp = (held & ftc).sum(), (held & ~ftc).sum()
    return {"ftc_rate": ftc.mean(),
            "prevented_share_of_customers": tp / len(scored),       # "prevents x% out of y%"
            "prevented_share_of_ftc": tp / ftc.sum(),
            "good_held_share_of_customers": fp / len(scored),
            "good_per_caught": fp / tp if tp else np.inf,
            "margin_saved": -scored.loc[held & ftc, "margin"].sum(),
            "margin_lost": scored.loc[held & ~ftc, "margin"].sum()}


def preauth_review(df: pd.DataFrame) -> dict:
    """Does a card pre-authorisation on its own already solve it? Volume that fails, and FTC left among passers."""
    fails = df["can_pass_preauth"] == 0
    return {"fail_share": fails.mean(),
            "ftc_rate_without_preauth": df["ftc"].mean(),
            "ftc_rate_after_preauth": df.loc[~fails, "ftc"].mean(),
            "ftc_left_after_preauth": df.loc[~fails, "ftc"].sum() / df["ftc"].sum()}


def roi(scored: pd.DataFrame, threshold: float, looked_up: int, prices: Prices = Prices()) -> pd.DataFrame:
    """Net margin gained by the policy vs. the data bill, for both pricing options."""
    p = prevention(scored, threshold)
    gain = p["margin_saved"] - p["margin_lost"]
    rows = []
    for name, price in [("Stand-alone (A)", prices.standalone), ("Bundled (B)", prices.bundled)]:
        cost = looked_up * price
        rows.append({"pricing": name, "net_margin_gain": gain, "data_cost": cost, "roi": gain / cost})
    return pd.DataFrame(rows).set_index("pricing")


def scorecard(dq: dict, stab: pd.DataFrame, prev: dict, money: pd.DataFrame, lim: Limits = Limits()) -> pd.DataFrame:
    rows = [
        ("Data quality", "Important fields filled", f"{dq['null_important']:.1%} missing", dq["null_important"] <= lim.max_null_important),
        ("Data quality", "Agrees with our own risk score", f"corr {dq['validation_corr']:+.2f}", abs(dq["validation_corr"]) >= lim.min_validation_corr),
        ("Prediction", "Signal holds on newer customers", f"{stab['kept'].mean():.0%} of test-period correlation kept", stab["kept"].mean() >= lim.min_signal_kept),
        ("Prediction", "Enough of the problem prevented", f"{prev['prevented_share_of_ftc']:.0%} of FTC customers", prev["prevented_share_of_ftc"] >= lim.min_ftc_prevented),
        ("Prediction", "Mistakes cost less than they save", f"${prev['margin_lost']:,.0f} lost on good customers vs. ${prev['margin_saved']:,.0f} saved ({prev['margin_lost'] / prev['margin_saved']:.0%})",
         prev["margin_lost"] / prev["margin_saved"] <= lim.max_mistake_cost),
        ("Cost-benefit", "Pays for itself (stand-alone price)", f"ROI {money.loc['Stand-alone (A)', 'roi']:.1f}x", money.loc["Stand-alone (A)", "roi"] >= lim.min_roi),
        ("Cost-benefit", "Pays for itself (bundled price)", f"ROI {money.loc['Bundled (B)', 'roi']:.1f}x", money.loc["Bundled (B)", "roi"] >= lim.min_roi),
    ]
    return pd.DataFrame(rows, columns=["area", "criterion", "result", "passed"])


def verdict(card: pd.DataFrame) -> str:
    failed = card.loc[~card["passed"], "criterion"].tolist()
    if not failed:
        return "Go: keep the bureau data and move the model to production."
    if set(failed) <= {"Pays for itself (stand-alone price)"}:
        return "Go only at the bundled price."
    return ("No-go as a blocking model. Failed: " + "; ".join(c.lower() for c in failed) +
            ". Keep the data only for softer uses (segmentation, box personalisation), and only at a price it can pay for.")
