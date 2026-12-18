# Results (synthetic data: 40,000 customers, 30% fail-to-charge)

## 0. The problem: scale vs. customer quality

| Cohorts | Customers | FTC rate | AOV | Margin per customer | LTV M6 |
|---|---|---|---|---|---|
| Discounted fee (Jan-May) | 19,959 | 37% | $63 | $17 | $128 |
| Full fee (Jun-Dec) | 20,041 | 23% | $76 | $28 | $161 |

The cheaper entry brings more customers but a much higher fail-to-charge rate. The question: can we keep the volume and screen out the riskiest customers before shipping?

## 1. Third-party data: quality and correlation

| Bureau field | Missing |
|---|---|
| household_segment | 10% |
| has_credit_card | 10% |
| credit_risk_score | 13% |
| income_range | 13% |
| online_frequent_shopper | 23% |
| spend_range_apparel | 30% |

Spearman correlation with fail-to-charge (FTC), first-box value (AOV) and 6-month LTV:

| Feature | FTC | AOV | LTV M6 |
|---|---|---|---|
| household_segment | -0.31 | +0.46 | +0.44 |
| income_range | -0.29 | +0.42 | +0.40 |
| spend_range_apparel | -0.24 | +0.35 | +0.34 |
| age | -0.16 | +0.24 | +0.23 |
| has_credit_card | -0.16 | +0.23 | +0.22 |
| online_frequent_shopper | -0.05 | +0.07 | +0.08 |
| nb_card_tries | +0.18 | -0.25 | -0.24 |
| payment_risk_score | +0.25 | -0.37 | -0.34 |
| credit_risk_score | +0.26 | -0.39 | -0.37 |

## 2. Model comparison (5-fold cross-validation, threshold 0.5)

| Features | Model | Coverage | Accuracy | AUC | Precision | Recall |
|---|---|---|---|---|---|---|
| V1 | logistic_regression | 100% | 0.721 ± 0.003 | 0.696 | 0.59 | 0.21 |
| V1 | knn | 100% | 0.717 ± 0.002 | 0.680 | 0.57 | 0.22 |
| V1 | decision_tree | 100% | 0.716 ± 0.002 | 0.685 | 0.57 | 0.22 |
| V1 | random_forest | 100% | 0.721 ± 0.002 | 0.698 | 0.60 | 0.20 |
| V1 | xgboost | 100% | 0.721 ± 0.001 | 0.698 | 0.59 | 0.23 |
| V2 | logistic_regression | 85% | 0.728 ± 0.003 | 0.724 | 0.60 | 0.29 |
| V2 | knn | 85% | 0.724 ± 0.005 | 0.709 | 0.58 | 0.30 |
| V2 | decision_tree | 85% | 0.723 ± 0.003 | 0.698 | 0.60 | 0.24 |
| V2 | random_forest | 85% | 0.727 ± 0.003 | 0.718 | 0.61 | 0.25 |
| V2 | xgboost | 85% | 0.727 ± 0.002 | 0.718 | 0.60 | 0.27 |
| V3 | logistic_regression | 72% | 0.728 ± 0.004 | 0.723 | 0.60 | 0.29 |
| V3 | knn | 72% | 0.722 ± 0.003 | 0.708 | 0.57 | 0.29 |
| V3 | decision_tree | 72% | 0.722 ± 0.004 | 0.699 | 0.60 | 0.23 |
| V3 | random_forest | 72% | 0.726 ± 0.003 | 0.719 | 0.61 | 0.24 |
| V3 | xgboost | 72% | 0.726 ± 0.003 | 0.717 | 0.60 | 0.28 |
| V4 | logistic_regression | 56% | 0.726 ± 0.007 | 0.726 | 0.59 | 0.29 |
| V4 | knn | 56% | 0.720 ± 0.006 | 0.711 | 0.57 | 0.29 |
| V4 | decision_tree | 56% | 0.717 ± 0.002 | 0.700 | 0.56 | 0.28 |
| V4 | random_forest | 56% | 0.724 ± 0.004 | 0.721 | 0.60 | 0.24 |
| V4 | xgboost | 56% | 0.724 ± 0.003 | 0.719 | 0.59 | 0.28 |
| V5 | logistic_regression | 56% | 0.732 ± 0.005 | 0.737 | 0.60 | 0.31 |
| V5 | knn | 56% | 0.725 ± 0.006 | 0.718 | 0.59 | 0.28 |
| V5 | decision_tree | 56% | 0.719 ± 0.004 | 0.704 | 0.57 | 0.26 |
| V5 | random_forest | 56% | 0.730 ± 0.006 | 0.734 | 0.63 | 0.25 |
| V5 | xgboost | 56% | 0.732 ± 0.006 | 0.733 | 0.60 | 0.31 |

## 3. Choosing the threshold on margin (XGBoost, V5)

| Hold if p ≥ | Customers held | Precision | Recall | Margin vs. shipping everyone | Unpaid balance |
|---|---|---|---|---|---|
| 20% | 64.2% | 0.40 | 0.85 | $-177,941 | $72,474 |
| 30% | 43.8% | 0.47 | 0.68 | $-69,448 | $149,770 |
| 40% | 27.6% | 0.53 | 0.49 | $-14,425 | $224,593 |
| 50% | 15.6% | 0.60 | 0.31 | $+8,465 | $287,939 |
| 60% | 8.0% | 0.66 | 0.18 | $+10,147 | $333,979 |
| 70% | 3.6% | 0.74 | 0.09 | $+8,362 | $360,944 |
| 80% | 1.2% | 0.83 | 0.03 | $+3,616 | $376,599 |

Best threshold on margin: **55%** (holds 11% of customers, +$10,223 margin vs. shipping everyone).

Outcome by confusion-matrix cell at that threshold:

| Cell | Customers | AOV | Margin | Unpaid balance |
|---|---|---|---|---|
| FN (ship, fails) | 5,122 | $103,662 | $-126,445 | $313,177 |
| FP (hold, would pay) | 940 | $60,558 | $24,386 | $0 |
| TN (ship, pays) | 14,685 | $1,373,062 | $645,708 | $0 |
| TP (hold, would fail) | 1,607 | $23,804 | $-34,609 | $70,708 |

Three-way policy:

| Action | Share | Actual FTC rate | Avg margin |
|---|---|---|---|
| don't ship | 8% | 66% | $-6 |
| extra check | 36% | 42% | $10 |
| ship | 56% | 17% | $35 |

## 4. Next steps

### Simple rules (depth-2 decision tree)

| Rule | Share of customers | FTC rate |
|---|---|---|
| credit_risk_score > 650.5 and payment_risk_score > 25.5 | 21% | 50% |
| credit_risk_score > 650.5 and payment_risk_score <= 25.5 | 23% | 34% |
| credit_risk_score <= 650.5 and payment_risk_score > 23.5 | 16% | 32% |
| credit_risk_score <= 650.5 and payment_risk_score <= 23.5 | 40% | 17% |

### Pre-authorisation for risky customers

| Pre-authorise | Checked | FTC rate of shipped | Margin vs. no pre-auth | Unpaid balance |
|---|---|---|---|---|
| everyone | 100% | 17.2% | $+48,237 | $173,912 |
| p ≥ 30% | 44% | 21.7% | $+46,475 | $256,320 |
| p ≥ 40% | 28% | 24.2% | $+34,069 | $297,288 |
| p ≥ 50% | 16% | 26.5% | $+21,931 | $332,262 |
| no one | 0% | 30.1% | $+0 | $383,886 |

### Customer Quality Score (CQS) clusters

| Cluster | Share | FTC rate | AOV | Margin | LTV M6 |
|---|---|---|---|---|---|
| Q1 | 18% | 9% | $102 | $47 | $229 |
| Q2 | 23% | 19% | $83 | $32 | $173 |
| Q3 | 38% | 32% | $64 | $19 | $128 |
| Q4 | 21% | 57% | $39 | $-0 | $70 |

### Box composition by cluster (simulation, illustrative assumptions)

| Cluster | Base box | Base margin | Best box | Best margin | Uplift |
|---|---|---|---|---|---|
| Q1 | 7 items: 3 low / 4 mid | $62.9 | 8 items: 0 low / 5 mid / 3 high | $93.4 | +49% |
| Q2 | 7 items: 3 low / 4 mid | $50.5 | 8 items: 0 low / 5 mid / 3 high | $69.3 | +37% |
| Q3 | 7 items: 3 low / 4 mid | $28.2 | 8 items: 0 low / 8 mid / 0 high | $35.4 | +25% |
| Q4 | 7 items: 3 low / 4 mid | $-6.0 | 5 items: 5 low / 0 mid / 0 high | $-1.9 | loss reduced |

## 5. Scenario analysis (% change vs. base case)

Population: discounted-fee cohorts the model can score. Higher-fee scenario assumes half the acquisition with the customer mix of full-price cohorts.

| Scenario | Customers | Revenue | Margin | AOV | Margin per customer | Unpaid balance | 6-month LTV |
|---|---|---|---|---|---|---|---|
| Base: discounted fee, ship all | 11,113 | $702k | $191k | $63 | $17 | $232k | $1,411k |
| Higher fee (50% of volume) | -50% | -39% | **-18%** | +21% | +64% | -68% | -37% |
| Discounted fee + hold p ≥ 70% | -6% | -2% | **+4%** | +4% | +11% | -9% | -2% |
| Discounted fee + hold p ≥ 60% | -13% | -6% | **+5%** | +8% | +21% | -18% | -5% |
| Discounted fee + hold p ≥ 50% | -25% | -14% | **+4%** | +15% | +38% | -34% | -12% |
| Discounted fee + hold p ≥ 40% | -42% | -28% | **-5%** | +24% | +63% | -53% | -25% |
| Discounted fee + hold p ≥ 30% | -61% | -47% | **-23%** | +36% | +96% | -73% | -44% |

## 6. Sensitivity of the model's margin gain (hold p ≥ 55%, assumptions ±20%)

| Assumption | -20% | Base | +20% |
|---|---|---|---|
| Share of non-payers | $3,301 (-68%) | $10,223 | $17,145 (+68%) |
| Loss per non-payer | $3,301 (-68%) | $10,223 | $17,145 (+68%) |
| Margin per paying customer | $15,100 (+48%) | $10,223 | $5,346 (-48%) |

Margin gain by threshold when the share of non-payers changes:

| Non-payers | p ≥ 30% | p ≥ 40% | p ≥ 50% | p ≥ 60% | p ≥ 70% |
|---|---|---|---|---|---|
| -20% non-payers | $-90,303 | $-29,076 | $-835 | $5,159 | $5,904 |
| -10% non-payers | $-79,875 | $-21,750 | $3,815 | $7,653 | $7,133 |
| base | $-69,448 | $-14,425 | $8,465 | $10,147 | $8,362 |
| +10% non-payers | $-59,020 | $-7,100 | $13,116 | $12,641 | $9,591 |
| +20% non-payers | $-48,592 | $226 | $17,766 | $15,135 | $10,820 |

## 7. Strategy toolkit

### Cost matrix (average per customer)

| Customer | AOV | First-box margin | LTV M6 |
|---|---|---|---|
| pays | $92 | $43 | $198 |
| fails to pay | $19 | $-24 | $19 |

Holding a non-payer avoids $24; holding a payer gives up $43 now and $198 of 6-month revenue. Break-even on first-box margin: hold only when p > **64%** (a rule of thumb; the threshold sweep in section 3 uses each customer's actual values).

### Action ladder

| FTC probability | Share of customers | Actual FTC rate | Good customers in band | Action |
|---|---|---|---|---|
| 0%-10% | 13.2% | 8% | 12.2% | ship |
| 10%-20% | 22.6% | 15% | 19.2% | ship |
| 20%-30% | 20.4% | 26% | 15.1% | ship |
| 30%-40% | 16.1% | 35% | 10.5% | ship |
| 40%-50% | 12.0% | 44% | 6.7% | extra payment check |
| 50%-60% | 7.6% | 54% | 3.5% | extra payment check |
| 60%-70% | 4.4% | 60% | 1.8% | extra payment check |
| 70%-80% | 2.4% | 70% | 0.7% | extra payment check |
| 80%-90% | 1.1% | 81% | 0.2% | don't ship |
| 90%-100% | 0.1% | 97% | 0.0% | don't ship |

### Rollout

| Stage | What happens |
|---|---|
| Shadow | Score every new customer but don't act; compare predictions with what actually happens. |
| Experiment | A/B test: the policy on a random share of new customers, everyone else shipped as usual. |
| Scale | Roll out to all customers if the test group's margin per customer wins; keep a small hold-out. |
| Check & balance | Monthly: precision, recall, FTC rate per band and threshold review; retrain on drift. |

A/B test sizing (hold p ≥ 55%): uplift of $0.46 margin per customer against a standard deviation of $34 needs **88,641 customers per arm** (5% significance, 80% power). The money effect is small against customer-level noise, so the test should run on the FTC rate first and confirm margin over a longer window.

## 8. Go / no-go review of the bureau data (hold p ≥ 55%)

| Area | Criterion | Result | Pass |
|---|---|---|---|
| Data quality | Important fields filled | 3.2% missing | ✓ |
| Data quality | Agrees with our own risk score | corr +0.38 | ✓ |
| Prediction | Signal holds on newer customers | 83% of test-period correlation kept | ✓ |
| Prediction | Enough of the problem prevented | 24% of FTC customers | ✗ |
| Prediction | Mistakes cost less than they save | $24,386 lost on good customers vs. $34,609 saved (70%) | ✓ |
| Cost-benefit | Pays for itself (stand-alone price) | ROI 0.5x | ✗ |
| Cost-benefit | Pays for itself (bundled price) | ROI 1.1x | ✗ |

**Verdict:** No-go as a blocking model. Failed: enough of the problem prevented; pays for itself (stand-alone price); pays for itself (bundled price). Keep the data only for softer uses (segmentation, box personalisation), and only at a price it can pay for.

Signal stability (Spearman correlation with FTC):

| Field | Test period | Later period | Kept |
|---|---|---|---|
| credit_risk_score | +0.26 | +0.21 | 80% |
| income_range | -0.29 | -0.24 | 83% |
| household_segment | -0.31 | -0.27 | 87% |

Prevention: the policy stops 7.2% of customers out of a 30% FTC rate (24% of the problem), while holding 4.2% of customers who would have paid.

Pre-authorisation alone: 19% of customers fail the hold; among those who pass, the FTC rate is still 17% (vs. 30%), so 45% of non-payers get through.

Data cost vs. net margin gained (illustrative prices per lookup):

| Pricing | Net margin gain | Data cost | ROI |
|---|---|---|---|
| Stand-alone (A) | $10,223 | $21,632 | 0.5x |
| Bundled (B) | $10,223 | $9,013 | 1.1x |

## 9. The two trade-offs

### Coverage vs. accuracy (best model per feature set)

| Features | Best model | Customers covered | Accuracy | AUC | Recall at 0.5 |
|---|---|---|---|---|---|
| V1 | xgboost | 100% | 0.721 | 0.698 | 0.23 |
| V2 | logistic_regression | 85% | 0.728 | 0.724 | 0.29 |
| V3 | logistic_regression | 72% | 0.728 | 0.723 | 0.29 |
| V4 | logistic_regression | 56% | 0.726 | 0.726 | 0.29 |
| V5 | logistic_regression | 56% | 0.732 | 0.737 | 0.31 |

| Option | Customers covered | AUC |
|---|---|---|
| Rich model only (V5) | 56% | 0.733 |
| Cascade (V5, else V1) | 100% | 0.717 |

### Better average KPIs vs. less total cash (threshold)

| Policy | Customers | AOV | Margin per customer | Total revenue | Total margin | Revenue lost per $1 of AOV gained |
|---|---|---|---|---|---|---|
| ship everyone | 22,354 | $70 | $23 | $1,561k | $509k | - |
| hold p ≥ 80% | 22,089 | $70 | $23 | $1,556k | $513k | $7.3k |
| hold p ≥ 70% | 21,552 | $72 | $24 | $1,542k | $517k | $10.8k |
| hold p ≥ 60% | 20,561 | $73 | $25 | $1,506k | $519k | $16.0k |
| hold p ≥ 50% | 18,866 | $76 | $27 | $1,437k | $518k | $19.5k |
| hold p ≥ 40% | 16,176 | $80 | $31 | $1,301k | $495k | $24.6k |
| hold p ≥ 30% | 12,568 | $86 | $35 | $1,085k | $440k | $28.9k |
