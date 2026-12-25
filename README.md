# A Diabetes Prediction System

A machine learning project built with Python and Streamlit using the CDC Diabetes Health Indicators dataset. The project has two separate applications: a public portfolio demonstration and a private production-oriented system.

**Public Demo:** https://judkizz-diabetes-prediction-demo.streamlit.app/

## Application Screenshots

### Application Overview
![Application Overview](screenshots/Application%20Overview.png)

### Individual Prediction
![Individual Prediction](screenshots/Individual%20Prediction.png)

### Batch Prediction
![Batch Prediction](screenshots/Batch%20Prediction.png)

### Model Information
![Model Information](screenshots/Model%20Information.png)

## Project Architecture

The project is divided into two environments.

### 1. Public Portfolio Demonstration

The public application demonstrates the trained machine learning model and its prediction capabilities.

Features:
- Individual predictions through an interactive form.
- CSV batch predictions.
- Downloadable prediction results.
- Model information and evaluation metrics.
- Input validation.

This application uses the trained CDC model and operates independently of the private database.

### 2. Private Production System

A separate Streamlit application connected to a Neon PostgreSQL database. It extends the prediction workflow with persistent records, monitoring, and model lifecycle management.

Implemented capabilities:

- **Individual and batch predictions:** Generate predictions using the registered CDC model.
- **Prediction storage:** Save prediction records and their input features in Neon PostgreSQL.
- **Prediction history:** Retrieve and review previously generated predictions.
- **Model version tracking:** Associate predictions with registered model versions and thresholds.
- **Monitoring dashboard:** Track prediction volume, class distribution, prediction sources, and probability patterns.
- **Data drift monitoring:** Compare incoming production data with the reference dataset.
- **Verified outcome management:** Record independently verified outcomes against stored predictions.
- **Model performance monitoring:** Evaluate model performance when verified outcomes become available.
- **Controlled retraining workflow:** Evaluate candidate models using verified outcomes before considering any production model update.

The private application is maintained separately from the public demonstration. Its database connection and production records are not included in the public repository.

## Dataset

The project uses the CDC Diabetes Health Indicators dataset from the UCI Machine Learning Repository.

- Dataset records: 253,680
- Input features: 21
- Target variable: `Diabetes_binary`
- Class 0: No diabetes
- Class 1: Diabetes or prediabetes

Dataset source: https://archive.ics.uci.edu/dataset/891/cdc+diabetes+health+indicators

## Model Development

Three classification algorithms were evaluated:

- Logistic Regression
- Random Forest
- HistGradientBoosting

HistGradientBoosting was selected as the current model based on its performance across the evaluation metrics.

The classification threshold was set to 0.25 following threshold analysis.

## Model Performance

Evaluation was conducted on a held-out test set.

| Metric | Result |
|---|---:|
| Accuracy | 81.75% |
| Precision | 39.40% |
| Recall | 57.58% |
| F1-score | 46.79% |
| ROC-AUC | 83.00% |
| PR-AUC | 43.20% |

These results reflect performance on the evaluation dataset and do not establish clinical validity.

## Technical Decisions and Evaluation

### Handling Class Imbalance

The dataset contains a higher proportion of negative cases than positive cases. Approximately 86.07% of records belong to class 0, while 13.93% belong to class 1.

Because of this imbalance, accuracy alone was not sufficient for evaluating the models. Precision, recall, F1-score, ROC-AUC, and PR-AUC were also considered to provide a broader assessment of classification performance.

### Model Selection

Three classification algorithms were evaluated:

- Logistic Regression
- Random Forest
- HistGradientBoosting

HistGradientBoosting was selected as the current model based on its overall evaluation results. It achieved an ROC-AUC of 83.00% and an F1-score of 46.79% on the held-out test set.

### Classification Threshold

The classification threshold was set to 0.25 following threshold analysis rather than relying on the default 0.50 threshold.

At this threshold, the model achieved:

- Recall: 57.58%
- Precision: 39.40%
- F1-score: 46.79%

This reflects a trade-off between identifying positive cases and limiting false-positive predictions. The threshold is a modelling decision for this dataset and should not be interpreted as a clinically established cutoff.

### Evaluation Limitations

The evaluation results are based on the CDC Diabetes Health Indicators dataset. They do not establish how the model will perform in a different population or real-world clinical setting.

The project therefore treats predictions as machine learning outputs rather than medical diagnoses. Further performance assessment requires independently verified outcomes.

## Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- Streamlit
- PostgreSQL
- Neon
- Joblib

## Public Demo: Run Locally

Clone the public repository:

```bash
git clone https://github.com/Jud-kizz/diabetes-prediction-demo.git
cd diabetes-prediction-demo
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Run the application:

```bash
streamlit run app.py
```

## Public Repository Structure

```text
diabetes-prediction-demo/
├── app.py
├── requirements.txt
├── README.md
├── models/
│   └── histgradientboosting_final.joblib
└── screenshots/
    ├── Application Overview.png
    ├── Individual Prediction.png
    ├── Batch Prediction.png
    └── Model Information.png
```

## Important Limitations

This project is an educational and technical demonstration, not a clinically validated diagnostic system. Its predictions should not be used as medical diagnoses or to make treatment decisions.

The private production workflow includes monitoring and verified-outcome capabilities, but reliable real-world performance assessment and retraining depend on collecting sufficient independently verified outcomes.

## Author

**Judah Anuulopo**

GitHub: https://github.com/Jud-kizz

LinkedIn: https://linkedin.com/in/anuulopojudah