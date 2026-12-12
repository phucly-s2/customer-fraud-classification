import numpy as np
import pandas as pd

from fraud.data import generate
from fraud.decision import action_bands, label, threshold_sweep
from fraud.explore import correlations, null_share
from fraud.models import FEATURE_SETS, dataset
from fraud.next_steps import best_box_per_cluster, customer_quality_score, tree_rules


def _scored(n=2000, seed=1):
    df = generate(n=n, seed=seed)
    rng = np.random.default_rng(0)
    df["ftc_probability"] = np.clip(0.3 * df["ftc"] + rng.uniform(0, 0.7, n), 0, 1)   # informative fake score
    return df


def test_data_has_realistic_gaps_and_signal():
    df = generate(n=5000)
    nulls = null_share(df)
    assert nulls["spend_range_apparel"] > nulls["credit_risk_score"] > 0.05
    corr = correlations(df)
    assert corr.loc["payment_risk_score", "ftc"] > 0 > corr.loc["income_range", "ftc"]


def test_more_bureau_fields_means_less_coverage():
    df = generate(n=5000)
    cov = {v: len(dataset(df, v)[0]) for v in FEATURE_SETS}
    assert cov["V1"] == len(df) and cov["V2"] >= cov["V3"] >= cov["V4"]


def test_confusion_labels_and_threshold_sweep():
    s = _scored()
    lab = label(s, 0.5)
    assert set(lab) <= {"TN (ship, pays)", "FN (ship, fails)", "TP (hold, would fail)", "FP (hold, would pay)"}
    sweep = threshold_sweep(s)
    assert sweep["held_share"].is_monotonic_decreasing
    bands = action_bands(s, 0.3, 0.6)
    assert bands.loc["don't ship", "ftc_rate"] > bands.loc["ship", "ftc_rate"]


def test_cqs_orders_customers_by_risk():
    s = _scored(n=4000)
    k = s.assign(cqs=customer_quality_score(s)).groupby("cqs")["ftc"].mean()
    assert k["Q1"] < k["Q4"]


def test_rules_and_box_simulation():
    rules = tree_rules(generate(n=5000), ["payment_risk_score", "nb_card_tries"])
    assert abs(rules["share"].sum() - 1) < 1e-9
    best = best_box_per_cluster().set_index("cluster")
    assert best.loc["Q1", "best_margin"] > best.loc["Q4", "best_margin"]


def test_scenarios_are_relative_to_base_and_sensitivity_moves_the_right_way():
    from fraud.scenarios import margin_gain, scenario_table
    s = _scored(n=4000)
    _, pct = scenario_table(s)
    assert (pct.iloc[0] == 0).all()
    assert pct.loc["Discounted fee + hold p ≥ 30%", "customers"] < pct.loc["Discounted fee + hold p ≥ 70%", "customers"] <= 0
    assert margin_gain(s, 0.5, loss=1.2) > margin_gain(s, 0.5) > margin_gain(s, 0.5, loss=0.8)
