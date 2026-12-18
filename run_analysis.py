"""Full analysis on synthetic data: explore -> compare models -> choose threshold -> next steps."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from fraud.data import generate
from fraud.decision import action_bands, outcome_table, threshold_sweep
from fraud.explore import correlations, null_share
from fraud.models import compare, out_of_fold_scores
from fraud.next_steps import best_box_per_cluster, cluster_kpis, preauth_simulation, tree_rules

OUT = Path("results"); OUT.mkdir(exist_ok=True)
BLUE, ORANGE, GREY = "#257de0", "#f47230", "#8a8a8a"
md = []
df = generate()
md += [f"# Results (synthetic data: {len(df):,} customers, {df['ftc'].mean():.0%} fail-to-charge)", ""]

# 0. the problem: a discounted sign-up fee scales acquisition but brings weaker customers
promo = df.groupby(np.where(df["cohort_month"].dt.month <= 5, "Discounted fee (Jan-May)", "Full fee (Jun-Dec)")).agg(
    customers=("ftc", "size"), ftc_rate=("ftc", "mean"), aov=("aov", "mean"), margin=("margin", "mean"), ltv_m6=("ltv_m6", "mean"))
md += ["## 0. The problem: scale vs. customer quality", "",
       "| Cohorts | Customers | FTC rate | AOV | Margin per customer | LTV M6 |", "|---|---|---|---|---|---|"]
md += [f"| {i} | {int(r.customers):,} | {r.ftc_rate:.0%} | ${r.aov:,.0f} | ${r.margin:,.0f} | ${r.ltv_m6:,.0f} |" for i, r in promo.iterrows()]
md += ["", "The cheaper entry brings more customers but a much higher fail-to-charge rate. The question: can we keep "
       "the volume and screen out the riskiest customers before shipping?", ""]

# 1. data quality and correlations
md += ["## 1. Third-party data: quality and correlation", "", "| Bureau field | Missing |", "|---|---|"]
md += [f"| {k} | {v:.0%} |" for k, v in null_share(df).items()]
corr = correlations(df)
md += ["", "Spearman correlation with fail-to-charge (FTC), first-box value (AOV) and 6-month LTV:", "",
       "| Feature | FTC | AOV | LTV M6 |", "|---|---|---|---|"]
md += [f"| {i} | {r.ftc:+.2f} | {r.aov:+.2f} | {r.ltv_m6:+.2f} |" for i, r in corr.iterrows()]
fig, ax = plt.subplots(figsize=(6.5, 4.5), dpi=150)
im = ax.imshow(corr.values, cmap="RdBu_r", vmin=-0.5, vmax=0.5)
ax.set_xticks(range(3), ["FTC", "AOV", "LTV M6"]); ax.set_yticks(range(len(corr)), corr.index)
for i in range(len(corr)):
    for j in range(3):
        ax.text(j, i, f"{corr.values[i, j]:+.2f}", ha="center", va="center", fontsize=8)
ax.set_title("Correlation of each feature with outcomes", fontsize=10)
fig.colorbar(im, ax=ax, shrink=0.8); fig.tight_layout(); fig.savefig(OUT / "correlations.png")

# 2. model comparison
cmp = compare(df)
md += ["", "## 2. Model comparison (5-fold cross-validation, threshold 0.5)", "",
       "| Features | Model | Coverage | Accuracy | AUC | Precision | Recall |", "|---|---|---|---|---|---|---|"]
md += [f"| {r.features} | {r.model} | {r.coverage:.0%} | {r.accuracy:.3f} ± {r.accuracy_std:.3f} | {r.auc:.3f} | {r.precision:.2f} | {r.recall:.2f} |"
       for r in cmp.itertuples()]
fig, ax = plt.subplots(figsize=(7, 4), dpi=150)
for model, color in zip(cmp["model"].unique(), ["#257de0", "#f47230", "#00b894", "#f2a600", "#6a4ce2"]):
    s = cmp[cmp["model"] == model]
    ax.plot(s["features"], s["auc"], marker="o", lw=2, color=color, label=model.replace("_", " "))
ax.set_ylabel("AUC (higher is better)"); ax.set_title("Model quality by feature set", fontsize=10)
ax.legend(frameon=False, fontsize=8); ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout(); fig.savefig(OUT / "model_comparison.png")

# 3. threshold choice on money
scored = out_of_fold_scores(df, "V5", "xgboost")
sweep = threshold_sweep(scored)
best = sweep.loc[sweep["margin_vs_ship_all"].idxmax()]
md += ["", "## 3. Choosing the threshold on margin (XGBoost, V5)", "",
       "| Hold if p ≥ | Customers held | Precision | Recall | Margin vs. shipping everyone | Unpaid balance |",
       "|---|---|---|---|---|---|"]
md += [f"| {r.threshold:.0%} | {r.held_share:.1%} | {r.precision:.2f} | {r.recall:.2f} | ${r.margin_vs_ship_all:+,.0f} | ${r.unpaid_balance:,.0f} |"
       for r in sweep.itertuples() if r.threshold in (0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8)]
md += ["", f"Best threshold on margin: **{best.threshold:.0%}** (holds {best.held_share:.0%} of customers, "
       f"+${best.margin_vs_ship_all:,.0f} margin vs. shipping everyone).", "",
       "Outcome by confusion-matrix cell at that threshold:", "",
       "| Cell | Customers | AOV | Margin | Unpaid balance |", "|---|---|---|---|---|"]
md += [f"| {i} | {int(r.customers):,} | ${r.aov:,.0f} | ${r.margin:,.0f} | ${r.outstanding:,.0f} |" for i, r in outcome_table(scored, best.threshold).iterrows()]
bands = action_bands(scored, check_from=0.3, block_from=0.6)
md += ["", "Three-way policy:", "", "| Action | Share | Actual FTC rate | Avg margin |", "|---|---|---|---|"]
md += [f"| {i} | {r.share:.0%} | {r.ftc_rate:.0%} | ${r.avg_margin:,.0f} |" for i, r in bands.iterrows()]
fig, ax = plt.subplots(figsize=(7, 4), dpi=150)
ax.plot(sweep["threshold"], sweep["margin_vs_ship_all"] / 1000, color=BLUE, lw=2, marker="o", ms=4)
ax.axhline(0, color=GREY, lw=0.8); ax.axvline(best.threshold, color=ORANGE, lw=1, ls="--")
ax.annotate(f"best: {best.threshold:.0%}", (best.threshold, best.margin_vs_ship_all / 1000), xytext=(8, -16),
            textcoords="offset points", fontsize=8, color=ORANGE)
ax.set_xlabel("Don't ship when FTC probability ≥"); ax.set_ylabel("Margin vs. shipping everyone ($k)")
ax.set_title("Holding risky customers: margin gained by threshold", fontsize=10)
ax.spines[["top", "right"]].set_visible(False); fig.tight_layout(); fig.savefig(OUT / "threshold.png")

# 4. next steps
rules = tree_rules(df, ["payment_risk_score", "nb_card_tries", "credit_risk_score"])
md += ["", "## 4. Next steps", "", "### Simple rules (depth-2 decision tree)", "",
       "| Rule | Share of customers | FTC rate |", "|---|---|---|"]
md += [f"| {r.rule} | {r.share:.0%} | {r.ftc_rate:.0%} |" for r in rules.itertuples()]
md += ["",
       "### Pre-authorisation for risky customers", "",
       "| Pre-authorise | Checked | FTC rate of shipped | Margin vs. no pre-auth | Unpaid balance |", "|---|---|---|---|---|"]
md += [f"| {r.preauth_from} | {r.checked_share:.0%} | {r.ftc_rate_shipped:.1%} | ${r.margin_vs_no_preauth:+,.0f} | ${r.unpaid_balance:,.0f} |"
       for r in preauth_simulation(scored).itertuples()]
md += ["", "### Customer Quality Score (CQS) clusters", "", "| Cluster | Share | FTC rate | AOV | Margin | LTV M6 |", "|---|---|---|---|---|---|"]
md += [f"| {i} | {r.share:.0%} | {r.ftc_rate:.0%} | ${r.aov:,.0f} | ${r.margin:,.0f} | ${r.ltv_m6:,.0f} |" for i, r in cluster_kpis(scored).iterrows()]
md += ["", "### Box composition by cluster (simulation, illustrative assumptions)", "",
       "| Cluster | Base box | Base margin | Best box | Best margin | Uplift |", "|---|---|---|---|---|---|"]
for r in best_box_per_cluster().itertuples():
    uplift = f"{r.uplift:+.0%}" if r.base_margin > 0 else "loss reduced"
    md.append(f"| {r.cluster} | {r.base_box} | ${r.base_margin:,.1f} | {r.best_box} | ${r.best_margin:,.1f} | {uplift} |")
(OUT / "results.md").write_text("\n".join(md) + "\n")
print("\n".join(md))

# 5. scenarios and sensitivity
from fraud.scenarios import scenario_table, sensitivity, threshold_grid

table, pct = scenario_table(scored)
md += ["", "## 5. Scenario analysis (% change vs. base case)", "",
       "Population: discounted-fee cohorts the model can score. Higher-fee scenario assumes half the acquisition "
       "with the customer mix of full-price cohorts.", "",
       "| Scenario | Customers | Revenue | Margin | AOV | Margin per customer | Unpaid balance | 6-month LTV |",
       "|---|---|---|---|---|---|---|---|"]
for name, r in pct.iterrows():
    if name.startswith("Base"):
        b = table.loc[name]
        md.append(f"| {name} | {b.customers:,.0f} | ${b.revenue/1e3:,.0f}k | ${b.margin/1e3:,.0f}k | ${b.aov:,.0f} | ${b.aom:,.0f} | "
                  f"${b.unpaid_balance/1e3:,.0f}k | ${b.ltv_m6_total/1e3:,.0f}k |")
    else:
        md.append(f"| {name} | {r.customers:+.0%} | {r.revenue:+.0%} | **{r.margin:+.0%}** | {r.aov:+.0%} | {r.aom:+.0%} | "
                  f"{r.unpaid_balance:+.0%} | {r.ltv_m6_total:+.0%} |")
fig, ax = plt.subplots(figsize=(8, 4.2), dpi=150)
names = [n for n in pct.index if not n.startswith("Base")]
x = np.arange(len(names))
for i, (col, color, lab) in enumerate([("revenue", BLUE, "Revenue"), ("margin", ORANGE, "Margin"), ("unpaid_balance", "#00b894", "Unpaid balance")]):
    ax.bar(x + (i - 1) * 0.26, pct.loc[names, col] * 100, 0.26, color=color, label=lab)
ax.axhline(0, color=GREY, lw=0.8)
ax.set_xticks(x, [n.replace("Discounted fee + ", "").replace(" (50% of volume)", "\n(50% volume)") for n in names], fontsize=8)
ax.set_ylabel("% change vs. base case"); ax.set_title("Scenarios vs. base case (discounted fee, ship everyone)", fontsize=10)
ax.legend(frameon=False, fontsize=8); ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout(); fig.savefig(OUT / "scenarios.png")

sens = sensitivity(scored, best.threshold)
md += ["", f"## 6. Sensitivity of the model's margin gain (hold p ≥ {best.threshold:.0%}, assumptions ±20%)", "",
       "| Assumption | -20% | Base | +20% |", "|---|---|---|---|"]
md += [f"| {i} | ${r['-20%']:,.0f} ({r['-20%']/r.base-1:+.0%}) | ${r.base:,.0f} | ${r['+20%']:,.0f} ({r['+20%']/r.base-1:+.0%}) |"
       for i, r in sens.iterrows()]
grid = threshold_grid(scored)
md += ["", "Margin gain by threshold when the share of non-payers changes:", "",
       "| Non-payers | " + " | ".join(grid.columns) + " |", "|---|" + "---|" * len(grid.columns)]
md += [f"| {i} | " + " | ".join(f"${v:,.0f}" for v in r) + " |" for i, r in grid.iterrows()]
(OUT / "results.md").write_text("\n".join(md) + "\n")
print("\n".join(md[-25:]))

# 7. strategy toolkit: cost matrix, action ladder, rollout
from fraud.decision import action_ladder, break_even_probability, cost_matrix
from fraud.next_steps import ROLLOUT, ab_test_size

cm = cost_matrix(scored)
be = break_even_probability(scored)
md += ["", "## 7. Strategy toolkit", "", "### Cost matrix (average per customer)", "",
       "| Customer | AOV | First-box margin | LTV M6 |", "|---|---|---|---|"]
md += [f"| {i} | ${r.aov:,.0f} | ${r.margin:,.0f} | ${r.ltv_m6:,.0f} |" for i, r in cm.iterrows()]
md += ["", f"Holding a non-payer avoids ${-cm.loc['fails to pay', 'margin']:,.0f}; holding a payer gives up "
       f"${cm.loc['pays', 'margin']:,.0f} now and ${cm.loc['pays', 'ltv_m6']:,.0f} of 6-month revenue. "
       f"Break-even on first-box margin: hold only when p > **{be:.0%}** (a rule of thumb; the threshold sweep in section 3 uses each customer's actual values).", "",
       "### Action ladder", "", "| FTC probability | Share of customers | Actual FTC rate | Good customers in band | Action |", "|---|---|---|---|---|"]
lad = action_ladder(scored)
md += [f"| {iv.left:.0%}-{iv.right:.0%} | {r.share:.1%} | {r.ftc_rate:.0%} | {r.good_customers_share:.1%} | {r.action} |" for iv, r in lad.iterrows()]
fig, ax = plt.subplots(figsize=(7.5, 4), dpi=150)
labels = [f"{iv.left:.0%}" for iv in lad.index]
good = lad["good_customers_share"] * 100
bad = lad["share"] * 100 - good
ax.bar(labels, good, color=BLUE, label="Pays", width=0.7)
ax.bar(labels, bad, bottom=good, color=ORANGE, label="Fails to pay", width=0.7)
for i, (a, h) in enumerate(zip(lad["action"], lad["share"] * 100)):
    ax.text(i, h + 0.4, {"ship": "ship", "extra payment check": "check", "don't ship": "hold"}[a], ha="center", fontsize=7, color=GREY)
ax.set_xlabel("FTC probability band (from)"); ax.set_ylabel("% of customers")
ax.set_title("Who sits in each risk band, and what we do with them", fontsize=10)
ax.legend(frameon=False, fontsize=8); ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout(); fig.savefig(OUT / "action_ladder.png")

ab = ab_test_size(scored, best.threshold)
md += ["", "### Rollout", "", "| Stage | What happens |", "|---|---|"] + [f"| {a} | {b} |" for a, b in ROLLOUT]
md += ["", f"A/B test sizing (hold p ≥ {best.threshold:.0%}): uplift of ${ab['uplift_per_customer']:,.2f} margin per customer against a "
       f"standard deviation of ${ab['sd']:,.0f} needs **{ab['n_per_arm']:,} customers per arm** (5% significance, 80% power). "
       "The money effect is small against customer-level noise, so the test should run on the FTC rate first and confirm margin over a longer window."]

# 8. go / no-go review of the bureau data
from fraud import review

later = generate(n=20_000, seed=8, start="2024-03-01", bureau_noise=0.6)
dq, stab = review.data_quality(df), review.signal_stability(df, later)
prev = review.prevention(scored, best.threshold)
money = review.roi(scored, best.threshold, looked_up=int(df["bureau_matched"].sum()))
card = review.scorecard(dq, stab, prev, money)
pre = review.preauth_review(df)
md += ["", f"## 8. Go / no-go review of the bureau data (hold p ≥ {best.threshold:.0%})", "",
       "| Area | Criterion | Result | Pass |", "|---|---|---|---|"]
md += [f"| {r.area} | {r.criterion} | {r.result} | {'✓' if r.passed else '✗'} |" for r in card.itertuples()]
md += ["", f"**Verdict:** {review.verdict(card)}", "",
       "Signal stability (Spearman correlation with FTC):", "", "| Field | Test period | Later period | Kept |", "|---|---|---|---|"]
md += [f"| {i} | {r.test_period:+.2f} | {r.later_period:+.2f} | {r.kept:.0%} |" for i, r in stab.iterrows()]
md += ["", f"Prevention: the policy stops {prev['prevented_share_of_customers']:.1%} of customers out of a {prev['ftc_rate']:.0%} FTC rate "
       f"({prev['prevented_share_of_ftc']:.0%} of the problem), while holding {prev['good_held_share_of_customers']:.1%} of customers who would have paid.", "",
       f"Pre-authorisation alone: {pre['fail_share']:.0%} of customers fail the hold; among those who pass, the FTC rate is still "
       f"{pre['ftc_rate_after_preauth']:.0%} (vs. {pre['ftc_rate_without_preauth']:.0%}), so {pre['ftc_left_after_preauth']:.0%} of non-payers get through.", "",
       "Data cost vs. net margin gained (illustrative prices per lookup):", "", "| Pricing | Net margin gain | Data cost | ROI |", "|---|---|---|---|"]
md += [f"| {i} | ${r.net_margin_gain:,.0f} | ${r.data_cost:,.0f} | {r.roi:.1f}x |" for i, r in money.iterrows()]
(OUT / "results.md").write_text("\n".join(md) + "\n")
print("\n".join(md[-45:]))

# 9. the two trade-offs
from fraud.tradeoffs import cascade_scores, cascade_summary, coverage_accuracy, kpi_vs_cash

ca = coverage_accuracy(cmp)
casc = cascade_summary(df, cascade_scores(df), scored)
md += ["", "## 9. The two trade-offs", "", "### Coverage vs. accuracy (best model per feature set)", "",
       "| Features | Best model | Customers covered | Accuracy | AUC | Recall at 0.5 |", "|---|---|---|---|---|---|"]
md += [f"| {i} | {r.model} | {r.coverage:.0%} | {r.accuracy:.3f} | {r.auc:.3f} | {r.recall:.2f} |" for i, r in ca.iterrows()]
md += ["", "| Option | Customers covered | AUC |", "|---|---|---|"]
md += [f"| {i} | {r.coverage:.0%} | {r.auc:.3f} |" for i, r in casc.iterrows()]
fig, ax = plt.subplots(figsize=(6.5, 4), dpi=150)
ax.plot(ca["coverage"] * 100, ca["auc"], color=BLUE, lw=2, marker="o", ms=8)
for v, r in ca.iterrows():
    ax.annotate(v, (r.coverage * 100, r.auc), xytext=(6, -12 if v == "V5" else 6), textcoords="offset points", fontsize=8)
c = casc.loc["Cascade (V5, else V1)"]
ax.plot(c.coverage * 100, c.auc, marker="D", ms=9, color=ORANGE, ls="none", label="Cascade: V5, else V1")
ax.set_xlabel("Customers the model can score (%)"); ax.set_ylabel("AUC (higher is better)")
ax.set_title("More data fields: more accurate, fewer customers covered", fontsize=10)
ax.legend(frameon=False, fontsize=8, loc="lower left"); ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout(); fig.savefig(OUT / "coverage_vs_accuracy.png")

kc = kpi_vs_cash(scored)
md += ["", "### Better average KPIs vs. less total cash (threshold)", "",
       "| Policy | Customers | AOV | Margin per customer | Total revenue | Total margin | Revenue lost per $1 of AOV gained |",
       "|---|---|---|---|---|---|---|"]
md += [f"| {i} | {int(r.customers):,} | ${r.aov:,.0f} | ${r.margin_per_customer:,.0f} | ${r.revenue/1e3:,.0f}k | ${r.margin/1e3:,.0f}k | "
       + ("-" if np.isnan(r.revenue_lost_per_1_aov) else f"${r.revenue_lost_per_1_aov/1e3:,.1f}k") + " |" for i, r in kc.iterrows()]
fig, ax = plt.subplots(figsize=(7, 4), dpi=150)
x = [("all" if t > 1 else f"{t:.0%}") for t in kc["threshold"]]
base = kc.iloc[0]
for col, color, lab in [("margin_per_customer", ORANGE, "Margin per customer"), ("margin", BLUE, "Total margin"), ("revenue", GREY, "Total revenue")]:
    y = (kc[col] / base[col] - 1) * 100
    ax.plot(x, y, color=color, lw=2, marker="o", ms=4)
    ax.annotate(lab, (len(x) - 1, y.iloc[-1]), xytext=(6, 0), textcoords="offset points", fontsize=8, color=color, va="center")
ax.axhline(0, color=GREY, lw=0.8)
ax.set_xlabel("Hold customers with FTC probability ≥ (all = ship everyone)"); ax.set_ylabel("% change vs. shipping everyone")
ax.set_title("Stricter threshold: better per-customer KPIs, less total cash", fontsize=10)
ax.set_xlim(-0.3, len(x) + 1.2); ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout(); fig.savefig(OUT / "kpi_vs_cash.png")
(OUT / "results.md").write_text("\n".join(md) + "\n")
print("\n".join(md[-22:]))
