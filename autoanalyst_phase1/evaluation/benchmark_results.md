# AutoAnalyst System Performance Benchmark Report

## 1. Overall System KPIs
- **Datasets Tested:** 4
- **Pipeline Completion Rate:** 100.0% (4/4)
- **Average End-to-End Runtime:** 43.39 s
- **Average Peak Python Memory:** 3.15 MB
- **Average Initial Attribute Coverage:** 83.9%

## 2. Per-Dataset System Performance
| Dataset | Shape | Status | Total Time (s) | Peak RAM (MB) | Coverage (%) | Charts | Best Model | Best Score |
|---|---|---|---:|---:|---:|---:|---|---|
| breast_cancer_classification.csv | 579x31 | completed | 18.032 | 9.92 | 35.5% | 4 | Random Forest | Acc 96.5% / F1 96.5% |
| broken_dataset.csv | 50x4 | completed | 56.857 | 0.63 | 100.0% | 5 | Random Forest | Acc 50.0% / F1 48.5% |
| housing_regression.csv | 1506x8 | completed | 48.504 | 1.41 | 100.0% | 5 | Linear Regression | R2 0.0716 |
| synthetic_messy_stress.csv (Fault Test) | 265x5 | completed | 50.17 | 0.66 | 100.0% | 6 | Random Forest | Acc 64.0% / F1 56.8% |

## 3. Stage-Wise Latency Breakdown (Seconds)
| Dataset | Ingestion | Strategy | Cleaning | EDA | Insights | Organization | Modeling |
|---|---:|---:|---:|---:|---:|---:|---:|
| breast_cancer_classification.csv | 0.037 | 4.05 | 3.448 | 0.22 | 5.714 | 0.008 | 4.546 |
| broken_dataset.csv | 0.02 | 13.581 | 5.543 | 0.055 | 26.524 | 0.002 | 11.131 |
| housing_regression.csv | 0.01 | 9.14 | 10.786 | 0.093 | 17.827 | 0.002 | 10.645 |
| synthetic_messy_stress.csv (Fault Test) | 0.029 | 9.895 | 3.85 | 0.072 | 22.006 | 0.003 | 14.313 |
