# Credit Default Risk and Approval Strategy

Predicts each loan applicant's probability of default (PD) and sets the approval cutoff that maximizes profit after expected losses.

**Data:** Home Credit Default Risk (Kaggle): 307,511 loan applications plus 3.3M+ credit bureau and previous-application records.

**Tools:** AWS S3, AWS CLI, PySpark, pandas, scikit-learn, Matplotlib, Google Colab.

## Pipeline
1. **Ingest:** raw CSVs uploaded to S3 with the AWS CLI.
2. **Process (PySpark):** read from S3, fixed a placeholder error in employment length (365,243 days for about 55,000 applicants), built affordability ratios, aggregated bureau and previous-application history to one row per applicant, wrote Parquet back to S3.
3. **Model:** logistic regression champion vs gradient boosting challenger on a 60/20/20 train/validation/test split.
4. **Strategy:** profit simulation across PD cutoffs, expected loss check (EL = PD x LGD x EAD), sensitivity analysis.

## Results (test set)
| | Champion (logistic regression) | Challenger (gradient boosting) |
|---|---|---|
| Gini | 0.48 | 0.51 |

**Decision:** the challenger replaced the champion (rule: at least 2 Gini points better on unseen data).

| Strategy | Approval rate | Default rate of approved | Profit vs approve-all |
|---|---|---|---|
| Approve everyone | 100% | 8.1% | baseline |
| Profit-maximizing cutoff | 86% | 5.5% | +17.6% |

Expected losses on approved loans came within 4.4% of actual losses.

**Assumptions:** 10% net revenue on repaid loans, 60% loss given default, exposure = loan amount. The notebook tests how the cutoff moves under other values.

## Fairness
Gender, family status and number of children were excluded as model inputs.

## Next steps
- SHAP values for reason codes and monotonic constraints on key features
- Reject inference (the data only contains approved loans)
- Out-of-time validation and PSI drift monitoring
- Fairness testing for proxy effects

## How to run
Open `Credit_Risk_Approval_Strategy.ipynb` in Google Colab. You need a Kaggle API key and an S3 bucket; credentials are entered at runtime and never stored.
