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


from fraud import review
from fraud.decision import action_ladder, break_even_probability, cost_matrix
from fraud.next_steps import ab_test_size


def test_bureau_noise_weakens_signal_without_changing_default_data():
    a, b = generate(n=3000), generate(n=3000)
    assert a.drop(columns="cohort_month").equals(b.drop(columns="cohort_month"))
    later = generate(n=3000, bureau_noise=0.8)
    stab = review.signal_stability(a, later)
    assert (stab["kept"] < 1).all()
    assert (later["ftc"] == a["ftc"]).all()            # outcomes unchanged: only the bureau view is blurred


def test_break_even_and_cost_matrix():
    s = _scored()
    cm = cost_matrix(s)
    assert cm.loc["pays", "margin"] > 0 > cm.loc["fails to pay", "margin"]
    good, loss = cm.loc["pays", "margin"], -cm.loc["fails to pay", "margin"]
    assert np.isclose(break_even_probability(s), good / (good + loss))


def test_action_ladder_covers_everyone_in_order():
    lad = action_ladder(_scored(), check_from=0.4, block_from=0.8)
    assert lad["customers"].sum() == 2000
    assert list(lad["action"].iloc[[0, 5, 9]]) == ["ship", "extra payment check", "don't ship"]


def test_scorecard_and_verdict():
    s = _scored()
    dq = review.data_quality(generate(n=3000))
    stab = review.signal_stability(generate(n=3000), generate(n=3000, bureau_noise=0.3))
    prev = review.prevention(s, 0.6)
    assert 0 < prev["prevented_share_of_ftc"] <= 1
    cheap = review.roi(s, 0.6, looked_up=10, prices=review.Prices(standalone=0.01, bundled=0.01))
    card = review.scorecard(dq, stab, prev, cheap, review.Limits(min_ftc_prevented=0, max_mistake_cost=10))
    assert card["passed"].all() and review.verdict(card).startswith("Go")
    pricey = review.roi(s, 0.6, looked_up=10**7)
    card = review.scorecard(dq, stab, prev, pricey)
    assert review.verdict(card).startswith("No-go")


def test_ab_test_size_needs_fewer_customers_for_a_looser_test():
    s = _scored()
    strict = ab_test_size(s, 0.6, alpha=0.01, power=0.9)
    loose = ab_test_size(s, 0.6, alpha=0.10, power=0.7)
    assert 0 < loose["n_per_arm"] < strict["n_per_arm"]


from fraud.tradeoffs import kpi_vs_cash


def test_stricter_threshold_raises_kpis_and_cuts_volume():
    kc = kpi_vs_cash(_scored(), thresholds=(1.01, 0.8, 0.6))
    assert kc["customers"].is_monotonic_decreasing and kc["revenue"].is_monotonic_decreasing
    assert kc.loc["hold p ≥ 60%", "aov_gain"] >= 0 and np.isnan(kc.loc["ship everyone", "revenue_lost_per_1_aov"])
