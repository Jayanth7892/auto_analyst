# AutoAnalyst Insight Correctness Evaluation

## 1. Ground-truth checks: 19/19 passed

| Dataset | Check | Result | Detail |
|---|---|---|---|
| store_sales | Exact duplicate rows removed | PASS | 25 |
| store_sales | 'Rs. 1,299' prices parsed to correct mean | PASS | 1127.45 vs true 1127.45 |
| store_sales | Order ID not treated as a measurement | PASS | numeric=['units_sold', 'unit_price', 'revenue', 'shipping_paid', 'delivery_days', 'rating'] |
| store_sales | Peak month and its revenue correct | PASS | 2025-10 1222773.0 vs true 2025-10 1222773.0 |
| store_sales | Lowest month and its revenue correct | PASS | 2025-02 237586.0 vs true 2025-02 237586.0 |
| store_sales | Top region by revenue correct | PASS | West vs true West |
| store_sales | Missing ratings (12%) reported to the Insight Agent | PASS | {'rating': {'count': 144, 'pct': 12.0}, 'returned': {'count': 30, 'pct': 2.5}} |
| store_sales | Filled-in ratings do not distort averages or correlations | PASS | mean 3.489 vs 3.489, r -0.877 vs -0.877 |
| store_sales | Column 'shipping_paid' not mistaken for an ID | PASS | ['delivery_days', 'rating', 'revenue', 'shipping_paid', 'unit_price', 'units_sold'] |
| store_sales | Results are valid JSON for the browser | PASS | ok |
| store_sales | Direction 'slow delivery -> returned' is correct and stated | PASS | r=0.68, stated for class=Yes, true r with 'Yes'=0.680 |
| store_sales | Model does not learn from invented (imputed) labels | PASS | trained/tested on 1170 rows, truly labelled 1170, best Logistic Regression {'accuracy': 0.8333, 'precision': 0.8318, 'recall': 0.8333, 'f1_score': 0.8322} |
| store_sales | 0/1 target treated as yes/no, not as a quantity | PASS | classification, class=1 |
| houses | 'Q1'..'Q4' stays a category | PASS | ['locality', 'sale_quarter'] |
| houses | Known-formula price is learnable (R2 >= 0.95) | PASS | Linear Regression {'mae': 326748.1349, 'rmse': 408431.0546, 'r2_score': 0.9918, 'r2': 0.9918} |
| houses | Scale-sensitive KNN gets a fair chance (R2 >= 0.80) | PASS | {'mae': 811422.1571, 'rmse': 1043099.5178, 'r2_score': 0.9464, 'r2': 0.9464} |
| houses | Missing prices not imputed as training answers | PASS | 560 vs 560 |
| edge_cases | Empty/constant/true-false columns give valid JSON | PASS | ok |
| edge_cases | Mixed '500g' and '1.5kg' not silently mixed up | PASS | max/min=8.00, true 8.0 |

## 2. Insight Agent output (store_sales)

| Run | Written by | Numbers cited | Grounded | Planted facts found | Attribute coverage |
|---:|---|---:|---:|---:|---:|
| 1 | LLM | 38 | 100.0% | 100.0% | 90.9% |

Run 1: ungrounded numbers shown to user = none; caught in first draft = none; insights removed = 0; planted facts missed = none
