# Diabetes Risk Prediction System

A machine-learning project developed using the CDC Diabetes Health Indicators dataset. The system uses a HistGradientBoosting classifier to estimate the likelihood of belonging to the diabetes or prediabetes class based on 21 health and demographic indicators.

## Project Overview

This project has two separate implementations:

### 1. Public Demonstration Application

A Streamlit application that demonstrates the machine-learning model and prediction functionality.

Features:
- Individual predictions using 21 input features.
- CSV batch prediction.
- Input validation.
- Downloadable prediction results.
- Model performance information.

### 2. Private Production-Oriented Implementation

A separate database-connected application developed to explore the operational requirements of a machine-learning prediction system.

Features:
- Neon PostgreSQL integration.
- Individual and batch prediction storage.
- Prediction history.
- Prediction monitoring dashboard.
- Data drift monitoring.
- Verified outcome tracking.
- Controlled model retraining workflow.

The private implementation is maintained separately and is not included in this repository.

## Machine Learning

**Dataset:** CDC Diabetes Health Indicators  
**Algorithm:** HistGradientBoosting Classifier  
**Model version:** cdc-v1.0  
**Input features:** 21  
**Decision threshold:** 0.25

### Held-out Test Performance

| Metric | Result |
|---|---:|
| Accuracy | 81.75% |
| Precision | 39.40% |
| Recall | 57.58% |
| F1-score | 46.79% |
| ROC-AUC | 83.00% |
| PR-AUC | 43.20% |

The decision threshold was selected during model evaluation. The positive class represents diabetes or prediabetes in the source dataset.

## Technologies

- Python
- Pandas
- NumPy
- Scikit-learn
- Streamlit
- Joblib
- PostgreSQL and Neon (private implementation)

## Run Locally

Clone this repository and install the dependencies:

```bash
pip install -r requirements.txt
```

Start the application:

```bash
streamlit run app.py
```

## Repository Structure

```text
diabetes-prediction-demo/
├── app.py
├── requirements.txt
├── README.md
└── models/
    └── histgradientboosting_final.joblib
```

## Limitations

This project is a machine-learning demonstration and is not a clinically validated diagnostic tool. Its predictions should not be used as a substitute for medical assessment or laboratory testing.

## Author

Judah Anuulopo