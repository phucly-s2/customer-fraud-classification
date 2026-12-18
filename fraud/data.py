"""Synthetic customers for a try-at-home subscription box. No company or bureau data is used.

Two sources, as in practice:
- internal pre-purchase data: signup cohort, age, region, card type, number of card attempts, payment risk score
- third-party credit-bureau data (matched by name/address/email): household segment, presence of a credit card,
  credit risk score, income range, apparel spend range, online-shopper flag. Not every customer is matched,
  and some fields are emptier than others.

The target is `ftc` = 1 when the customer is never fully charged for what they kept (fraud / fail-to-charge).
A hidden "quality" drives both payment behaviour and spend, so the features are informative but noisy.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

REGIONS = ["Northeast", "Southeast", "Midwest", "Southwest", "West"]
SEGMENTS = list("ABCDEFGHIJK")   # lifestyle household segments


def generate(n: int = 40_000, seed: int = 3, start: str = "2023-01-01", bureau_noise: float = 0.0) -> pd.DataFrame:
    """`start` sets the first cohort month. `bureau_noise` > 0 blurs the link between bureau fields and the
    customer (stale or poorly matched records), to simulate a later period where the bureau signal has weakened."""
    rng = np.random.default_rng(seed)
    q = rng.normal(0, 1, n)                                   # hidden customer quality
    cohort = pd.to_datetime(start) + pd.to_timedelta(rng.integers(0, 12, n) * 30, "D")
    cohort = cohort.to_period("M").to_timestamp()
    promo = (cohort.month <= 5).astype(int)                   # a discounted sign-up fee attracts weaker customers
    q = q - 0.35 * promo

    age = np.clip(np.round(38 + 9 * q * 0.5 + rng.normal(0, 10, n)), 18, 75).astype(int)
    region = rng.choice(REGIONS, n, p=[0.2, 0.25, 0.2, 0.15, 0.2])
    card = np.where(rng.random(n) < 1 / (1 + np.exp(-(0.4 + 0.8 * q))), "credit",
                    np.where(rng.random(n) < 0.85, "debit", "prepaid"))
    tries = rng.poisson(np.exp(-1.6 - 0.9 * q)).clip(0, 4)
    risk = np.clip(rng.normal(18 - 9 * q, 12), 0, 99).round()

    seg_score = q + rng.normal(0, 0.8, n)
    segment = np.array(SEGMENTS)[np.clip(((seg_score + 2.5) / 5 * len(SEGMENTS)).astype(int), 0, len(SEGMENTS) - 1)]
    has_cc = (rng.random(n) < 1 / (1 + np.exp(-(0.8 + 0.9 * q)))).astype(float)
    credit_risk = np.clip(np.round(rng.normal(600 - 120 * q, 140)), 100, 999)     # lower = better
    income = np.clip(np.round(5 + 1.6 * q + rng.normal(0, 1.6, n)), 1, 9)
    spend = np.clip(np.round(3.5 + 0.9 * q + rng.normal(0, 1.2, n)), 1, 6)
    online = (rng.random(n) < 0.45 + 0.1 * np.tanh(q)).astype(float)
    if bureau_noise > 0:                                       # separate generator: the default data stays identical
        r2 = np.random.default_rng(seed + 1000)
        seg_score = seg_score + r2.normal(0, 1.2 * bureau_noise, n)
        segment = np.array(SEGMENTS)[np.clip(((seg_score + 2.5) / 5 * len(SEGMENTS)).astype(int), 0, len(SEGMENTS) - 1)]
        credit_risk = np.clip(np.round(credit_risk + r2.normal(0, 200 * bureau_noise, n)), 100, 999)
        income = np.clip(np.round(income + r2.normal(0, 2.0 * bureau_noise, n)), 1, 9)
        spend = np.clip(np.round(spend + r2.normal(0, 1.5 * bureau_noise, n)), 1, 6)

    df = pd.DataFrame({
        "customer_id": np.arange(1, n + 1), "cohort_month": cohort, "age": age, "region": region,
        "card_type": card, "nb_card_tries": tries, "payment_risk_score": risk,
        "household_segment": segment, "has_credit_card": has_cc, "credit_risk_score": credit_risk,
        "income_range": income, "spend_range_apparel": spend, "online_frequent_shopper": online,
    })
    # bureau match: ~90% matched; within matches, some fields are emptier
    matched = rng.random(n) < 0.90
    bureau = ["household_segment", "has_credit_card", "credit_risk_score", "income_range", "spend_range_apparel", "online_frequent_shopper"]
    df.loc[~matched, bureau] = np.nan
    for col, miss in [("credit_risk_score", 0.03), ("income_range", 0.03), ("spend_range_apparel", 0.22), ("online_frequent_shopper", 0.15)]:
        df.loc[matched & (rng.random(n) < miss), col] = np.nan
    df["bureau_matched"] = matched.astype(int)

    # outcomes
    logit = -1.6 - 1.1 * q + 0.5 * promo + 0.25 * (card == "prepaid") + rng.normal(0, 0.7, n)
    df["ftc"] = (rng.random(n) < 1 / (1 + np.exp(-logit))).astype(int)
    df["can_pass_preauth"] = (rng.random(n) < np.where(df["ftc"] == 1, 0.45, 0.97)).astype(int)
    box_value = rng.normal(300, 25, n)
    keep_rate = np.clip(0.30 + 0.06 * q + rng.normal(0, 0.08, n), 0.05, 0.9)
    aov = box_value * keep_rate
    collected = np.where(df["ftc"] == 1, rng.uniform(0, 0.5, n), 1.0)
    cost = 0.38 * aov + 14
    df["aov"] = (aov * collected).round(2)
    df["margin"] = (aov * collected - cost).round(2)
    df["outstanding_balance"] = (aov * (1 - collected)).round(2)
    future = np.where(df["ftc"] == 1, 0, rng.gamma(2, 50 * np.exp(0.3 * q)))
    df["ltv_m6"] = (df["aov"] + future).round(2)
    return df
