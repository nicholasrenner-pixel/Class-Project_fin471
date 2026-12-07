# PausePoint - Results Summary

All numbers: TEST period only (days 61-90), 21,195 payments of which 362 are fraud (1.71%). Synthetic data, seed 471. Regenerate with `python -m scripts.build_all`.

Model selection (validation window days 46-60, PR-AUC): logistic regression 0.981, gradient boosting 0.984 -> **gradient_boosting** used in the blend. Logistic regression is kept for reason codes either way.

## 1. Detector comparison

| detector | precision | recall | false_positive_rate | f1 | pr_auc | roc_auc | alerts_per_day | alerts_per_1000 |
|---|---|---|---|---|---|---|---|---|
| Rules (status quo) | 0.429 | 0.185 | 0.004 | 0.259 | 0.204 | 0.652 | 5.200 | 7.360 |
| Isolation Forest | 0.433 | 0.561 | 0.013 | 0.489 | 0.508 | 0.946 | 15.6 | 22.1 |
| Logistic Regression | 0.546 | 0.895 | 0.013 | 0.678 | 0.878 | 0.994 | 19.8 | 28.0 |
| Gradient Boosting | 0.836 | 0.749 | 0.003 | 0.790 | 0.854 | 0.992 | 10.8 | 15.3 |
| PausePoint blend | 0.768 | 0.768 | 0.004 | 0.768 | 0.775 | 0.964 | 12.1 | 17.1 |

**Interpretation:** Logistic Regression has the best PR-AUC (0.878) versus 0.204 for the legacy rules. ROC-AUC is high for almost everything, which is exactly why it is not our headline metric: with ~1% fraud, ROC-AUC hides false alarms that PR-AUC exposes. The blend raises 12.1 alerts/day at 77% precision.

## 2. Tier outcomes at default cutoffs

| tier | payments | fraud_payments | legit_payments | fraud_dollars | fraud_dollars_stopped | fraud_dollars_missed |
|---|---|---|---|---|---|---|
| SEND | 20,833 | 84 | 20,749 | 9,326 | 0 | 9,326 |
| CONFIRM | 91 | 23 | 68 | 8,368 | 3,254 | 5,114 |
| HOLD | 271 | 255 | 16 | 385,601 | 347,041 | 38,560 |

**Interpretation:** 362 of 21,195 payments (1.7%) get any friction. HOLD contains 255 fraud payments and 16 legit ones; $9,326 of fraud still goes straight through in the SEND tier.

## 3. Recall by scenario (share of each scam's payments flagged)

| scenario | payments | Rules (status quo) | Isolation Forest | Logistic Regression | Gradient Boosting | PausePoint blend | blend_held |
|---|---|---|---|---|---|---|---|
| account_takeover | 54 | 0.611 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| romance_investment_scam | 92 | 0 | 0.380 | 0.946 | 0.957 | 0.967 | 0.848 |
| impersonation_scam | 55 | 0.618 | 0.855 | 0.964 | 0.982 | 1.000 | 0.964 |
| mule_ring | 84 | 0 | 0.774 | 0.905 | 0.893 | 0.917 | 0.833 |
| marketplace_overpayment_scam | 77 | 0 | 0.026 | 0.701 | 0 | 0.039 | 0 |

**Interpretation:** rules catch account takeover (61%) but only 0% of mule-ring payments, which look like ordinary payments one at a time; the blend flags 92% of them using network features. The hardest known scam for the blend is mule_ring (92%).

## 4. False positives by benign look-alike

| behaviour | payments | rules_alert_rate | confirm_rate | hold_rate | any_friction_rate |
|---|---|---|---|---|---|
| first_rent_new_landlord | 35 | 0 | 0.257 | 0.171 | 0.429 |
| new_supplier_business | 32 | 0.594 | 0.188 | 0 | 0.188 |
| car_purchase_private | 18 | 1.000 | 0.556 | 0.333 | 0.889 |
| tuition_payment | 25 | 0.960 | 0 | 0 | 0 |
| first_time_contractor | 41 | 0.439 | 0.317 | 0.073 | 0.390 |
| new_phone_usual_payee | 43 | 0 | 0 | 0 | 0 |
| normal | 20,639 | 0 | 0.001 | 0 | 0.002 |

**Interpretation:** the legit behaviour that gets the most friction is car_purchase_private (89% of those payments). Ordinary payments get friction 0.20% of the time.

## 5. Ablation: what do graph features, name-match and the memo model add?

| variant | blend_pr_auc | supervised_pr_auc | overall_recall | false_positive_rate | mule_ring_recall | impersonation_scam_recall |
|---|---|---|---|---|---|---|
| Full model | 0.775 | 0.854 | 0.768 | 0.004 | 0.917 | 1.000 |
| Without graph features | 0.722 | 0.809 | 0.771 | 0.007 | 0.821 | 1.000 |
| Without name-match (CoP) | 0.764 | 0.843 | 0.765 | 0.005 | 0.929 | 0.982 |
| Without memo model | 0.756 | 0.842 | 0.760 | 0.006 | 0.893 | 1.000 |

**Interpretation:** removing graph features changes mule-ring recall from 92% to 82% and blend PR-AUC from 0.775 to 0.722. Removing the Confirmation-of-Payee name match moves impersonation recall from 100% to 98% and blend PR-AUC to 0.764. Removing the memo model moves blend PR-AUC to 0.756, overall recall from 77% to 76% and impersonation recall to 100%.

## 6. Threshold sweep and cost-optimal cutoff

Single cutoff (score >= c -> HOLD): cost-optimal c = **46**, net benefit $345,236 over 30 days (precision 81%, recall 75%).

Best two-tier policy on a 5-point grid: CONFIRM >= 40, HOLD >= 45, net benefit $345,171. Default policy (40/75): net benefit $342,958.

| cutoff | precision | recall | false_positive_rate | alerts_per_day | net_benefit |
|---|---|---|---|---|---|
| 0 | 0.017 | 1.000 | 1.000 | 706 | -323,157 |
| 10 | 0.033 | 1.000 | 0.516 | 370 | 4,735 |
| 20 | 0.157 | 0.832 | 0.077 | 63.9 | 297,764 |
| 30 | 0.618 | 0.776 | 0.008 | 15.2 | 342,207 |
| 40 | 0.768 | 0.768 | 0.004 | 12.1 | 344,892 |
| 50 | 0.816 | 0.746 | 0.003 | 11.0 | 342,049 |
| 60 | 0.866 | 0.732 | 0.002 | 10.2 | 341,512 |
| 70 | 0.903 | 0.721 | 0.001 | 9.633 | 340,696 |
| 80 | 0.952 | 0.434 | 0.000 | 5.500 | 317,900 |
| 90 | 0.963 | 0.144 | 0.000 | 1.800 | 193,998 |
| 100 | 1.000 | 0.064 | 0 | 0.767 | 82,124 |

**Interpretation:** the optimum depends on the cost assumptions in config.py ($25 review, friction and churn costs, warning effectiveness). Change them and the optimal cutoff moves; the app's Cost & Thresholds page shows this live.

## 7. Status quo (rules) vs PausePoint

| system | holds_per_day | confirms_per_day | analyst_cost_per_day | legit_payments_with_friction_per_day | fraud_recall | fraud_dollars_stopped | fraud_dollars_missed | net_benefit_30d | net_benefit_annualized |
|---|---|---|---|---|---|---|---|---|---|
| Status quo: rules only | 5.200 | 0 | 130 | 3.000 | 0.185 | 220,374 | 182,921 | 215,806 | 2,625,640 |
| PausePoint (default tiers) | 9.000 | 3.000 | 226 | 2.800 | 0.768 | 350,295 | 52,999 | 342,958 | 4,172,659 |

**Interpretation:** versus the rules-only system, PausePoint changes holds/day from 5.2 to 9.0, fraud recall from 18% to 77%, and 30-day net benefit from $215,806 to $342,958 (~$4,172,659/year at this bank's simulated size).

## 8. Drift: a scam the model never saw

| detector | known_scams_recall | unseen_scam_recall |
|---|---|---|
| Rules (status quo) | 0.235 | 0 |
| Isolation Forest | 0.705 | 0.026 |
| Logistic Regression | 0.947 | 0.701 |
| Gradient Boosting | 0.951 | 0 |
| PausePoint blend | 0.965 | 0.039 |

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
| memo_scam_score | 0.003 |

**Interpretation:** the supervised model only knows the scams it was trained on: the blend flags 4% of the new marketplace scam versus 96% of known scams, and the isolation forest 3%. This is why monitoring, analyst feedback and retraining are required. Notably, the simpler logistic regression flags 70% of the unseen scam vs 0% for gradient boosting: the model that won on validation PR-AUC is more brittle to new patterns, a real performance-vs-robustness trade-off.

## 9. Fairness: friction on legitimate customers by group

age_band is NEVER a model input; it is used only here.

| age_band | legit_payments | confirm_rate | hold_rate | friction_rate | ratio_to_overall | fraud_payments | fraud_recall |
|---|---|---|---|---|---|---|---|
| 18-34 | 6,471 | 0.002 | 0.001 | 0.003 | 0.690 | 117 | 0.812 |
| 35-64 | 10,038 | 0.004 | 0.001 | 0.005 | 1.140 | 175 | 0.783 |
| 65+ | 4,324 | 0.004 | 0.001 | 0.005 | 1.150 | 70 | 0.657 |

| segment | legit_payments | confirm_rate | hold_rate | friction_rate | ratio_to_overall | fraud_payments | fraud_recall |
|---|---|---|---|---|---|---|---|
| personal | 16,034 | 0.003 | 0.001 | 0.004 | 1.070 | 355 | 0.763 |
| small_business | 4,799 | 0.003 | 0.000 | 0.003 | 0.780 | 7 | 1.000 |

**Interpretation:** the group with the most friction is age 65+ at 1.15x the overall legit friction rate. Above ~1.25x would warrant review of which features drive it (even without age as an input, proxies like amount or new payees can differ by age). Protection matters too: fraud recall is lowest for age 65+ (66%), a group often targeted by impersonation and romance scams.

## 9b. Sanity check: does a bigger payment ever lower the score?

| payments_tested | blend_share_score_dropped | gradient_boosting_share_score_dropped | logistic_regression_share_score_dropped |
|---|---|---|---|
| 500 | 0.024 | 0 | 0.050 |

**Interpretation:** we raised the amount by 60% on 500 test payments to new recipients. The blend score dropped for 2.4% of them and gradient boosting for 0.0%. Gradient boosting uses monotonic constraints on amount and session features because, in a one-off development experiment without them, it lowered risk for about 7% of these payments when the amount went up. Logistic regression drops for 5.0%: its four amount features are highly correlated, so some get opposite-sign coefficients. That is a known weakness of reading reason codes off correlated LR coefficients, and a reason to keep a human reviewing them.

## 10. Seed robustness

| seed | fraud_rate | chosen_supervised | blend_pr_auc | supervised_pr_auc | rules_pr_auc | blend_recall | blend_fpr |
|---|---|---|---|---|---|---|---|
| 471 | 0.013 | gradient_boosting | 0.775 | 0.854 | 0.204 | 0.768 | 0.004 |
| 1 | 0.013 | gradient_boosting | 0.769 | 0.832 | 0.189 | 0.749 | 0.003 |
| 2 | 0.013 | gradient_boosting | 0.782 | 0.858 | 0.192 | 0.765 | 0.005 |
| 3 | 0.012 | gradient_boosting | 0.731 | 0.834 | 0.200 | 0.767 | 0.004 |
| 4 | 0.014 | gradient_boosting | 0.800 | 0.863 | 0.161 | 0.779 | 0.004 |

**Interpretation:** across 5 independently generated datasets, blend PR-AUC is 0.771 +/- 0.023, so the conclusions do not hinge on one lucky random draw.

## Limitations

- Synthetic data: patterns were designed by us, so real-world performance will be lower and must be re-validated on real data before any use.
- Mule accounts are assumed to be held at our bank (so their outflows are visible). For external accounts, this needs consortium/network data.
- Labels are assumed correct; real fraud labels are delayed, noisy and incomplete. Report delays are modelled for graph features only: the supervised models train on every day 8-60 label, including fraud first reported after day 60, which slightly flatters the results.
- The test period has a higher fraud rate than the whole dataset because the never-seen marketplace scam only appears there.
- Dollar figures depend on assumptions in config.py; treat them as a sensitivity analysis, not a forecast.
- An alert is not a finding of wrongdoing; SAR decisions remain human compliance judgments.
