# PausePoint - Results Summary

All numbers: TEST period only (days 61-90), 21,195 payments of which 362 are fraud (1.71%). Synthetic data, seed 471. Regenerate with `python -m scripts.build_all`.

Model selection (validation window days 46-60, PR-AUC): logistic regression 0.969, gradient boosting 0.980 -> **gradient_boosting** used in the blend. Logistic regression is kept for reason codes either way.

## 1. Detector comparison

| detector | precision | recall | false_positive_rate | f1 | pr_auc | roc_auc | alerts_per_day | alerts_per_1000 |
|---|---|---|---|---|---|---|---|---|
| Rules (status quo) | 0.429 | 0.185 | 0.004 | 0.259 | 0.204 | 0.652 | 5.200 | 7.360 |
| Isolation Forest | 0.439 | 0.569 | 0.013 | 0.496 | 0.494 | 0.936 | 15.6 | 22.1 |
| Logistic Regression | 0.432 | 0.876 | 0.020 | 0.579 | 0.827 | 0.990 | 24.5 | 34.6 |
| Gradient Boosting | 0.765 | 0.738 | 0.004 | 0.751 | 0.842 | 0.991 | 11.6 | 16.5 |
| PausePoint blend | 0.674 | 0.760 | 0.006 | 0.714 | 0.756 | 0.965 | 13.6 | 19.2 |

**Interpretation:** Gradient Boosting has the best PR-AUC (0.842) versus 0.204 for the legacy rules. ROC-AUC is high for almost everything, which is exactly why it is not our headline metric: with ~1% fraud, ROC-AUC hides false alarms that PR-AUC exposes. The blend raises 13.6 alerts/day at 67% precision.

## 2. Tier outcomes at default cutoffs

| tier | payments | fraud_payments | legit_payments | fraud_dollars | fraud_dollars_stopped | fraud_dollars_missed |
|---|---|---|---|---|---|---|
| SEND | 20,787 | 87 | 20,700 | 10,354 | 0 | 10,354 |
| CONFIRM | 135 | 30 | 105 | 9,666 | 3,827 | 5,839 |
| HOLD | 273 | 245 | 28 | 383,274 | 344,947 | 38,327 |

**Interpretation:** 408 of 21,195 payments (1.9%) get any friction. HOLD contains 245 fraud payments and 28 legit ones; $10,354 of fraud still goes straight through in the SEND tier.

## 3. Recall by scenario (share of each scam's payments flagged)

| scenario | payments | Rules (status quo) | Isolation Forest | Logistic Regression | Gradient Boosting | PausePoint blend | blend_held |
|---|---|---|---|---|---|---|---|
| account_takeover | 54 | 0.611 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| romance_investment_scam | 92 | 0 | 0.359 | 0.946 | 0.891 | 0.902 | 0.783 |
| impersonation_scam | 55 | 0.618 | 0.945 | 0.964 | 0.982 | 1.000 | 0.964 |
| mule_ring | 84 | 0 | 0.786 | 0.893 | 0.857 | 0.893 | 0.786 |
| marketplace_overpayment_scam | 77 | 0 | 0.013 | 0.623 | 0.065 | 0.104 | 0 |

**Interpretation:** rules catch account takeover (61%) but only 0% of mule-ring payments, which look like ordinary payments one at a time; the blend flags 89% of them using network features. The hardest known scam for the blend is mule_ring (89%).

## 4. False positives by benign look-alike

| behaviour | payments | rules_alert_rate | confirm_rate | hold_rate | any_friction_rate |
|---|---|---|---|---|---|
| first_rent_new_landlord | 35 | 0 | 0.314 | 0.257 | 0.571 |
| new_supplier_business | 32 | 0.594 | 0.219 | 0 | 0.219 |
| car_purchase_private | 18 | 1.000 | 0.333 | 0.500 | 0.833 |
| tuition_payment | 25 | 0.960 | 0 | 0 | 0 |
| first_time_contractor | 41 | 0.439 | 0.293 | 0.122 | 0.415 |
| new_phone_usual_payee | 43 | 0 | 0 | 0 | 0 |
| normal | 20,639 | 0 | 0.003 | 0 | 0.004 |

**Interpretation:** the legit behaviour that gets the most friction is car_purchase_private (83% of those payments). Ordinary payments get friction 0.40% of the time.

## 5. Ablation: what do graph features and name-match add?

| variant | blend_pr_auc | supervised_pr_auc | overall_recall | false_positive_rate | mule_ring_recall | impersonation_scam_recall |
|---|---|---|---|---|---|---|
| Full model | 0.756 | 0.842 | 0.760 | 0.006 | 0.893 | 1.000 |
| Without graph features | 0.689 | 0.782 | 0.754 | 0.010 | 0.702 | 1.000 |
| Without name-match (CoP) | 0.725 | 0.832 | 0.760 | 0.008 | 0.905 | 0.982 |

**Interpretation:** removing graph features changes mule-ring recall from 89% to 70% and blend PR-AUC from 0.756 to 0.689. Removing the Confirmation-of-Payee name match moves impersonation recall from 100% to 98% and blend PR-AUC to 0.725.

## 6. Threshold sweep and cost-optimal cutoff

Single cutoff (score >= c -> HOLD): cost-optimal c = **63**, net benefit $342,838 over 30 days (precision 83%, recall 72%).

Best two-tier policy on a 5-point grid: CONFIRM >= 40, HOLD >= 60, net benefit $343,228. Default policy (40/75): net benefit $341,056.

| cutoff | precision | recall | false_positive_rate | alerts_per_day | net_benefit |
|---|---|---|---|---|---|
| 0 | 0.017 | 1.000 | 1.000 | 706 | -323,157 |
| 10 | 0.032 | 1.000 | 0.518 | 372 | 2,883 |
| 20 | 0.160 | 0.845 | 0.077 | 63.7 | 297,849 |
| 30 | 0.556 | 0.782 | 0.011 | 17.0 | 340,367 |
| 40 | 0.674 | 0.760 | 0.006 | 13.6 | 342,449 |
| 50 | 0.741 | 0.735 | 0.004 | 12.0 | 342,432 |
| 60 | 0.811 | 0.721 | 0.003 | 10.7 | 342,643 |
| 70 | 0.867 | 0.702 | 0.002 | 9.767 | 338,904 |
| 80 | 0.919 | 0.436 | 0.001 | 5.733 | 318,439 |
| 90 | 0.980 | 0.138 | 0 | 1.700 | 188,886 |
| 100 | 1.000 | 0.064 | 0 | 0.767 | 82,124 |

**Interpretation:** the optimum depends on the cost assumptions in config.py ($25 review, friction and churn costs, warning effectiveness). Change them and the optimal cutoff moves; the app's Cost & Thresholds page shows this live.

## 7. Status quo (rules) vs PausePoint

| system | holds_per_day | confirms_per_day | analyst_cost_per_day | legit_payments_with_friction_per_day | fraud_recall | fraud_dollars_stopped | fraud_dollars_missed | net_benefit_30d | net_benefit_annualized |
|---|---|---|---|---|---|---|---|---|---|
| Status quo: rules only | 5.200 | 0 | 130 | 3.000 | 0.185 | 220,374 | 182,921 | 215,806 | 2,625,640 |
| PausePoint (default tiers) | 9.100 | 4.500 | 228 | 4.400 | 0.760 | 348,774 | 54,521 | 341,056 | 4,149,516 |

**Interpretation:** versus the rules-only system, PausePoint changes holds/day from 5.2 to 9.1, fraud recall from 18% to 76%, and 30-day net benefit from $215,806 to $341,056 (~$4,149,516/year at this bank's simulated size).

## 8. Drift: a scam the model never saw

| detector | known_scams_recall | unseen_scam_recall |
|---|---|---|
| Rules (status quo) | 0.235 | 0 |
| Isolation Forest | 0.719 | 0.013 |
| Logistic Regression | 0.944 | 0.623 |
| Gradient Boosting | 0.919 | 0.065 |
| PausePoint blend | 0.937 | 0.104 |

Largest feature shifts, train vs test (PSI; >0.1 = investigate, >0.25 = major):

| feature | psi |
|---|---|
| pct_of_balance | 0.030 |
| amount_to_typical_ratio | 0.025 |
| payee_account_age_days | 0.012 |
| payee_out_degree_to_hub | 0.012 |
| amount_zscore | 0.011 |
| customer_account_age_days | 0.003 |
| payee_in_degree_7d | 0.003 |
| log_amount | 0.002 |

**Interpretation:** the supervised model only knows the scams it was trained on: the blend flags 10% of the new marketplace scam versus 94% of known scams, and the isolation forest 1%. This is why monitoring, analyst feedback and retraining are required. Notably, the simpler logistic regression flags 62% of the unseen scam vs 6% for gradient boosting: the model that won on validation PR-AUC is more brittle to new patterns, a real performance-vs-robustness trade-off.

## 9. Fairness: friction on legitimate customers by group

age_band is NEVER a model input; it is used only here.

| age_band | legit_payments | confirm_rate | hold_rate | friction_rate | ratio_to_overall | fraud_payments | fraud_recall |
|---|---|---|---|---|---|---|---|
| 18-34 | 6,471 | 0.005 | 0.001 | 0.006 | 0.940 | 117 | 0.795 |
| 35-64 | 10,038 | 0.005 | 0.001 | 0.007 | 1.080 | 175 | 0.783 |
| 65+ | 4,324 | 0.004 | 0.001 | 0.006 | 0.910 | 70 | 0.643 |

| segment | legit_payments | confirm_rate | hold_rate | friction_rate | ratio_to_overall | fraud_payments | fraud_recall |
|---|---|---|---|---|---|---|---|
| personal | 16,034 | 0.005 | 0.002 | 0.007 | 1.080 | 355 | 0.755 |
| small_business | 4,799 | 0.004 | 0.000 | 0.005 | 0.720 | 7 | 1.000 |

**Interpretation:** the group with the most friction is age 35-64 at 1.08x the overall legit friction rate. Above ~1.25x would warrant review of which features drive it (even without age as an input, proxies like amount or new payees can differ by age). Protection matters too: fraud recall is lowest for age 65+ (64%), a group often targeted by impersonation and romance scams.

## 9b. Sanity check: does a bigger payment ever lower the score?

| payments_tested | blend_share_score_dropped | gradient_boosting_share_score_dropped | logistic_regression_share_score_dropped |
|---|---|---|---|
| 500 | 0.008 | 0 | 0.058 |

**Interpretation:** we raised the amount by 60% on 500 test payments to new recipients. The blend score dropped for 0.8% of them and gradient boosting for 0.0%. Gradient boosting uses monotonic constraints on amount and session features because, in a one-off development experiment without them, it lowered risk for about 7% of these payments when the amount went up. Logistic regression drops for 5.8%: its four amount features are highly correlated, so some get opposite-sign coefficients. That is a known weakness of reading reason codes off correlated LR coefficients, and a reason to keep a human reviewing them.

## 10. Seed robustness

| seed | fraud_rate | chosen_supervised | blend_pr_auc | supervised_pr_auc | rules_pr_auc | blend_recall | blend_fpr |
|---|---|---|---|---|---|---|---|
| 471 | 0.013 | gradient_boosting | 0.756 | 0.842 | 0.204 | 0.760 | 0.006 |
| 1 | 0.013 | gradient_boosting | 0.773 | 0.824 | 0.189 | 0.766 | 0.007 |
| 2 | 0.013 | gradient_boosting | 0.756 | 0.839 | 0.192 | 0.762 | 0.006 |
| 3 | 0.012 | gradient_boosting | 0.718 | 0.821 | 0.200 | 0.728 | 0.006 |
| 4 | 0.014 | gradient_boosting | 0.769 | 0.851 | 0.161 | 0.789 | 0.006 |

**Interpretation:** across 5 independently generated datasets, blend PR-AUC is 0.755 +/- 0.019, so the conclusions do not hinge on one lucky random draw.

## Limitations

- Synthetic data: patterns were designed by us, so real-world performance will be lower and must be re-validated on real data before any use.
- Mule accounts are assumed to be held at our bank (so their outflows are visible). For external accounts, this needs consortium/network data.
- Labels are assumed correct; real fraud labels are delayed, noisy and incomplete. Report delays are modelled for graph features only: the supervised models train on every day 8-60 label, including fraud first reported after day 60, which slightly flatters the results.
- The test period has a higher fraud rate than the whole dataset because the never-seen marketplace scam only appears there.
- Dollar figures depend on assumptions in config.py; treat them as a sensitivity analysis, not a forecast.
- An alert is not a finding of wrongdoing; SAR decisions remain human compliance judgments.
