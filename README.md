# Telecom Customer Churn Prediction

Predicting which customers of a telecom provider will leave, and choosing who to target with a retention offer
based on **expected profit** rather than accuracy.

**Tools:** Python, scikit-learn (pipelines, GridSearchCV, permutation importance), pandas, matplotlib

## Data
IBM Telco Customer Churn - 7,043 customers, 21 columns (services, contract, billing, tenure). Churn rate 26.5%.
Loaded directly from IBM's GitHub, so the notebook runs with no manual download.

## Approach
- Cleaning: `TotalCharges` stored as text with 11 blanks - all are customers with tenure 0 (not billed yet), so 0 is correct, not an imputation guess.
- Features: number of services, average monthly spend, `charge_increase` (current bill vs historical average - a sign of a price rise), new-customer flag, auto-pay flag.
- Models in scikit-learn pipelines (no leakage from scaling/encoding): Logistic Regression, Random Forest, Gradient Boosting (+ small grid search), 5-fold stratified CV.
- **Threshold chosen with a cost model:** offer costs $50, a lost customer = 12 months of their bill, offer saves 30% of contacted churners.
- Permutation importance and a "call first" list for the retention team.

## Results (test set, 1,409 customers)

| Model | ROC-AUC | PR-AUC |
|---|---|---|
| Logistic Regression | 0.845 | 0.653 |
| Gradient Boosting (tuned) | 0.843 | 0.663 |
| Random Forest | 0.840 | 0.651 |
| Gradient Boosting | 0.830 | 0.633 |

- Logistic regression is as good as the tree models here, and much easier to explain.
- With the profit-based threshold (0.42) the model catches **86% of churners** (precision 48%).
- The top 10% highest-risk customers contain **28% of all churners - 2.9x lift** over random calling.

<!-- add roc_curves.png and importance.png from reports/figures -->

## Run
```python
!git clone https://github.com/spchandankandikattu/telecom-churn-prediction.git
%cd telecom-churn-prediction
!pip install -q -r requirements.txt
```

## Author

**S P Chandan Kandikattu** - [LinkedIn](https://www.linkedin.com/in/<your-profile>)
