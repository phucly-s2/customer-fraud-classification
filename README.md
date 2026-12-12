# Customer Fraud / Fail-to-Charge Classification

Predicts, **before the first box is shipped**, how likely a new subscription customer is to never pay for what they keep (fraud or fail-to-charge, "FTC"). It then turns that probability into business decisions and tests them under different scenarios: ship, add a payment check, or hold. It also feeds a **Customer Quality Score** used to personalize the box.

> Rebuilt from scratch on **synthetic data** (`fraud/data.py`). No company data, customer data or third-party bureau data is included.

## Data

| Source | Features |
|---|---|
| **Internal, pre-purchase** | Sign-up cohort, age, region, card type, number of card attempts, payment-processor risk score |
| **Third-party credit bureau** (e.g. Experian), matched on name / address / email | Household lifestyle segment, presence of a credit card, credit risk score, income range, apparel spend range, online frequent shopper |
| **Outcome** | FTC flag, first-box AOV, margin, unpaid balance, 6-month LTV |

## Process

### 1. Is the third-party data worth it? (`fraud/explore.py`)
- **Data quality:** the share of missing values per field. About 10% of customers aren't matched at all, and some fields (spend range, online shopper) are much emptier than others.
- **Correlation:** each feature is correlated with FTC, AOV and LTV, to keep the few fields that carry signal out of the hundred-plus a bureau provides.

![Correlations](results/correlations.png)

### 2. Which model and which features? (`fraud/models.py`)
Five classifiers are tested: **logistic regression, KNN, decision tree, random forest, XGBoost**. They're tested on five feature sets, from internal data only (V1, which covers every customer) to internal + all bureau fields (V5, which covers fewer customers because of missing data). Each is scored by 5-fold cross-validation: accuracy ± std, AUC, precision and recall, plus **coverage** (the share of customers the model can score).

![Model comparison](results/model_comparison.png)

**What the comparison shows:**
- Bureau data adds signal: AUC rises from about 0.70 with internal data to about 0.73–0.74 combined, but coverage drops to about 56%.
- Accuracy alone hides the real issue: at a 0.5 threshold, models catch only 20–30% of FTC customers (low recall).

### 3. Which threshold? Decided on money, not accuracy (`fraud/decision.py`)
The two kinds of mistake don't cost the same:

| | Actually pays | Actually fails to pay |
|---|---|---|
| **Ship** | ✅ margin earned | ❌ products and logistics lost |
| **Hold** | ❌ good customer's margin lost | ✅ loss avoided |

Every threshold is scored on total margin compared with shipping everyone:

![Threshold](results/threshold.png)

Holding too many customers destroys value: below about 45%, too many good customers are lost. The best threshold here is about **55%**. The probability works better as a **three-way policy**:

| Action | Share of customers | Actual FTC rate |
|---|---|---|
| Ship | 56% | 17% |
| Extra payment check | 36% | 42% |
| Don't ship | 8% | 66% |

### 4. Next steps (`fraud/next_steps.py`)
- **Simple rules:** a depth-2 decision tree turns the model into thresholds an operations team can apply without code (e.g. high credit risk and high payment risk gives a 50% FTC rate, vs. 17% for the safest group).
- **Pre-authorisation:** a card hold before shipping, simulated for everyone vs. only risky customers. Checking customers above a 30% probability keeps almost all the margin gain of checking everyone, with 56% fewer customers going through the extra step.
- **Customer Quality Score (CQS):** four clusters built from FTC probability, payment checks and income/spend data. Q1 has a 9% FTC rate and $229 LTV; Q4 has a 57% FTC rate and $70 LTV.
- **Box composition per cluster:** a simulation of box size and price mix. Best customers (Q1/Q2) earn more from 8 items with more mid and high-price products. Risky customers (Q4) lose less with fewer, cheaper items.

### 5. Scenario and sensitivity analysis (`fraud/scenarios.py`)
Every option is expressed as a **% change vs. the base case** (discounted sign-up fee, ship to everyone):

| Scenario | Customers | Revenue | Margin | Margin per customer | Unpaid balance |
|---|---|---|---|---|---|
| Higher sign-up fee (50% of volume) | -50% | -39% | **-18%** | +64% | -68% |
| Discounted fee + hold p ≥ 70% | -6% | -2% | **+4%** | +11% | -9% |
| Discounted fee + hold p ≥ 60% | -13% | -6% | **+5%** | +21% | -18% |
| Discounted fee + hold p ≥ 50% | -25% | -14% | **+4%** | +38% | -34% |
| Discounted fee + hold p ≥ 40% | -42% | -28% | **-5%** | +63% | -53% |
| Discounted fee + hold p ≥ 30% | -61% | -47% | **-23%** | +96% | -73% |

![Scenarios](results/scenarios.png)

**What it shows:**
- Raising the fee improves every per-customer KPI, but the lost volume costs 18% of total margin.
- Keeping the discounted fee and holding only the riskiest customers (p ≥ 50–60%) **grows total margin by about 5%** while cutting unpaid balances by 18–34%.
- Lower thresholds look great per customer (+96% margin per customer at 30%) but lose too much volume. The trade-off is between **average KPIs and total cash**.

**Sensitivity:** the margin gained from the model moves by ±68% when the share or cost of non-payers moves by ±20%, and by ∓48% when the margin of paying customers changes. A table also shows how the best threshold shifts: with 20% more non-payers, holding from 50% becomes the best option. The threshold should be reviewed whenever customer quality changes.

Full results: [`results/results.md`](results/results.md).

## Run it

```bash
pip install -r requirements.txt
python -m pytest -q
python run_analysis.py      # ~2 minutes: all tables and charts in results/
```

## Structure

```
fraud/data.py         synthetic customers: internal + bureau features, outcomes
fraud/explore.py      data quality and correlations
fraud/models.py       5 classifiers x 5 feature sets, cross-validation, out-of-fold scores
fraud/decision.py     confusion-matrix economics, threshold sweep, three-way policy
fraud/next_steps.py   decision-tree rules, pre-authorisation, CQS clusters, box composition
fraud/scenarios.py    scenario table (% vs. base case) and sensitivity analysis
run_analysis.py       runs everything and writes results/
```
