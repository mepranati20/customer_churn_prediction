# Customer Churn Prediction (Telco)

Predicting which telecom customers are likely to cancel their subscription, and finding out why, so a company can act before they leave.

## Business problem
Keeping an existing customer costs much less than finding a new one. This project builds a model that gives each customer a churn risk score, so a retention team can focus on the customers most likely to leave.

## Dataset
IBM Telco Customer Churn: 7,043 customers, 21 columns (contract type, tenure, services, monthly charges, and so on). Target: `Churn` (Yes/No). About 26.5% of customers churned.
Source: [Kaggle](https://www.kaggle.com/datasets/blastchar/telco-customer-churn)

## Approach
1. Cleaned the data (fixed `TotalCharges`, removed 11 rows with missing values)
2. Explored churn patterns with charts
3. Split into train (80%) and test (20%) **before** any preprocessing, to avoid data leakage
4. Built a preprocessing pipeline (scaling and one-hot encoding)
5. Trained Logistic Regression and Random Forest, with class weights to handle imbalance
6. Evaluated with recall, precision, ROC-AUC and 5-fold cross-validation
7. Identified the top churn drivers with permutation importance

## Results

| Model | ROC-AUC (test) | Recall (churners) | Cross-validated ROC-AUC |
|---|---|---|---|
| Logistic Regression | 0.835 | 0.79 | 0.846 |
| Random Forest | 0.837 | 0.79 | 0.847 |

- The model catches about 79% of customers who actually churn.
- Among the 10% of customers ranked riskiest, **75% actually churned**, compared with 27% overall.

![Churn by contract](contract.png)
![Top churn drivers](importance.png)

## Key insights
- Month-to-month customers churn at about 43%, compared with about 3% on two-year contracts.
- Churners had an average tenure of 18 months (median 10), compared with 38 months for customers who stayed.
- Fiber optic customers churn at about 42%, compared with about 19% for DSL.
- Customers without tech support or online security churn at about 42%, compared with about 15% for those who have them.

## Business recommendations
1. Offer incentives to move month-to-month customers onto 1-year or 2-year contracts.
2. Build an onboarding and check-in program for the first 6 to 12 months.
3. Bundle or trial tech support and online security for new customers.
4. Investigate fiber optic pricing and service quality.

## Limitations
- The data is a single snapshot, so it can't show *when* customers decided to leave.
- Findings show correlation, not proof of cause.
- Model performance would need to be checked on newer data before real use.

## Tools
Python, pandas, scikit-learn, matplotlib, seaborn

## How to run
Click the badge below to open the notebook in Google Colab, then choose **Runtime → Run all**. The dataset downloads automatically.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/https://github.com/mepranati20/customer-churn-prediction/blob/main/Customer_Churn_Prediction.ipynb)

## Author
Your Name | [LinkedIn](https://www.linkedin.com/in/mepranatipatro20)
