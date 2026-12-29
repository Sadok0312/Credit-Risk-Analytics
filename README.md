# Credit Risk Prediction & Customer Risk Analytics

A machine learning project designed to predict the probability of loan default and analyze customer credit risk using classification models and an interactive Streamlit dashboard.

## Project Overview

This project explores how machine learning can support banking credit risk assessment. It uses customer financial information to predict whether a client is likely to default on a loan.

The project includes data preprocessing, model training, performance evaluation, model comparison, risk segmentation, and an interactive dashboard.

## Dashboard Preview

The dashboard contains six main sections:

### 1. Overview
![Overview](screenshots/01_overview.png)

### 2. Data Analysis
![Data Analysis](screenshots/02_data_analysis.png)

### 3. Model Comparison
![Model Comparison](screenshots/03_model_comparison.png)

### 4. Random Forest Evaluation
![Random Forest Evaluation](screenshots/04_random_forest_evaluation.png)

### 5. Risk Segmentation
![Risk Segmentation](screenshots/05_risk_segmentation.png)

### 6. New Client Prediction
![New Client Prediction](screenshots/06_new_client_prediction.png)

## Dataset

The dataset contains **10,000 customer records** and 9 columns.

Features include:
- Age
- Annual income
- Loan amount
- Interest rate
- Loan duration
- Debt-to-income ratio
- Credit score
- Contract type

**Target variable:** `defaut`

- 0: No default
- 1: Default

## Data Preprocessing

The preprocessing pipeline includes:

- Missing value imputation using the mean for numerical variables.
- Missing value imputation using the most frequent value for categorical variables.
- Standardization of numerical features using StandardScaler.
- One-hot encoding of categorical features.
- Train-test split: 75% training and 25% testing.

## Machine Learning Models

Four classification algorithms were trained and compared:

1. Logistic Regression
2. K-Nearest Neighbors (KNN)
3. Decision Tree
4. Random Forest

## Model Performance

Results on the test dataset:

| Model | Accuracy | Precision | Recall | F1-score |
|---|---:|---:|---:|---:|
| Logistic Regression | 76.68% | 73.55% | 55.00% | 62.94% |
| KNN | 71.96% | 63.36% | 52.44% | 57.39% |
| Decision Tree | 75.80% | 77.26% | 46.44% | 57.98% |
| Random Forest | 76.08% | 75.95% | 49.11% | 59.65% |

**Best test F1-score:** Logistic Regression (62.94%).

**Random Forest OOB score:** 77.37%.

## Random Forest Evaluation

The Random Forest model uses Bootstrap sampling and Out-of-Bag (OOB) evaluation.

Its test accuracy is 76.08%, compared with 78.27% on the training set.

The confusion matrix and feature importance analysis are also included in the dashboard.

### Most Important Features

- Debt-to-income ratio: 52.15%
- Annual income: 23.27%
- Loan amount: 18.01%

## Customer Risk Segmentation

The test dataset contains 2,500 customers, divided into three risk categories:

| Risk Category | Customers | Percentage |
|---|---:|---:|
| Low Risk | 1,325 | 53% |
| Medium Risk | 850 | 34% |
| High Risk | 325 | 13% |

These categories are based on predicted default probabilities.

## Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Streamlit
- Jupyter Notebook
- Power BI

## Run the Streamlit Dashboard Locally

### 1. Clone the repository

```bash
git clone https://github.com/YOUR-USERNAME/credit-risk-dashboard.git
```

### 2. Open the project folder

```bash
cd credit-risk-dashboard
```

### 3. Install dependencies

```bash
py -m pip install -r requirements.txt
```

### 4. Run the application

```bash
py -m streamlit run app.py
```

The dashboard will open in your browser at:

`http://localhost:8501`

## Project Structure

```text
credit-risk-dashboard/
│
├── app.py
├── base_finance_supervisee.csv
├── credit_risk_results.csv
├── feature_importance.csv
├── requirements.txt
├── README.md
│
└── screenshots/
    ├── 01_overview.png
    ├── 02_data_analysis.png
    ├── 03_model_comparison.png
    ├── 04_random_forest_evaluation.png
    ├── 05_risk_segmentation.png
    └── 06_new_client_prediction.png
```

## Important Note

This project is developed for educational and academic purposes. Model predictions are experimental and should not be considered as professional banking or financial decisions.

---

**Academic Project – Credit Risk Prediction & Customer Risk Analytics**
