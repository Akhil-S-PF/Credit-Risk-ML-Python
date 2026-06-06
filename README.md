# Credit-Risk-ML-Python
Loan default prediction on 150K real borrower records — EDA, feature engineering, Logistic Regression &amp; Decision Tree (Scikit-learn). Decision Tree: ROC-AUC 0.856, caught 78% of defaulters.

# 🏦 Loan Default Prediction

**Tools:** Python · Pandas · NumPy · Scikit-learn · Matplotlib · Seaborn · SciPy

## Business Problem
Predict which borrowers will default on a loan within 2 years using
150,000 real financial records Source : [Give me some credit](https://www.kaggle.com/c/GiveMeSomeCredit) (Kaggle).
The project focuses on a common lending challenge: distinguishing higher-risk applicants from lower-risk applicants before issuing credit.

## Target Variable
SeriousDlqin2yrs   1 = Defaulted     0 = Did Not Default

## Results
| Model | Accuracy | ROC-AUC | Defaulters Caught |
|---|---|---|---|
| Logistic Regression | 76.0% | 0.836 | 75% |
| **Decision Tree** | **78.1%** | **0.856** | **78%** |

## Key Findings
- Borrowers under 30 default at 5× the rate of borrowers over 70
- Customers using >70% of credit limit default at 4× the rate of low users
- Engineered feature `TotalLatePayments` drove 68.8% of predictive power
- Income significantly impacts default rates (t-test p-value ≈ 0)

## Techniques
EDA · Feature Engineering · Hypothesis Testing · Logistic Regression ·
Decision Tree · StandardScaler · ROC-AUC · Confusion Matrix · Matplotlib · Seaborn

## Project Outcome

This project demonstrates how data analysis and machine learning can be used to identify higher-risk borrowers, uncover key drivers of default behavior, and support more informed lending decisions using real-world financial data.
