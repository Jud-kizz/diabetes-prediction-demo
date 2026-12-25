# A Diabetes Prediction System

A machine learning project built with Python and Streamlit using the **CDC Diabetes Health Indicators** dataset. It contains two separate applications:

- A **public portfolio demo** for individual and CSV-based predictions.
- A **separate private application** for prediction storage, monitoring, verified outcomes, and controlled model evaluation.

The public demo is available here:

**Live application:** https://judkizz-diabetes-prediction-demo.streamlit.app/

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

The project is maintained as two separate applications with different purposes.

### 1. Public Portfolio Demo

The public Streamlit application demonstrates the trained model and its prediction workflow.

**Features**
- Individual predictions through an interactive form.
- CSV batch predictions.
- Downloadable prediction results.
- Model information and evaluation metrics.
- Input validation for required features and supported value ranges.

The public demo runs independently of the private database. It does not store prediction records in Neon.

### 2. Private Monitoring and Model-Management Application

A separate Streamlit application connected to a Neon PostgreSQL database. It extends the prediction workflow with persistent records and model-monitoring capabilities.

**Implemented capabilities**
- **Individual and batch predictions:** Generate predictions using the registered CDC model.
- **Prediction storage:** Save prediction records and their input features in Neon PostgreSQL.
- **Prediction history:** Retrieve and review previously generated predictions.
- **Model version tracking:** Associate predictions with registered model versions and decision thresholds.
- **Monitoring dashboard:** Review prediction volume, class distribution, prediction sources, and probability patterns.
- **Data drift monitoring:** Compare incoming prediction data with the reference dataset.
- **Verified outcome management:** Record independently verified outcomes against stored predictions.
- **Verified performance monitoring:** Evaluate model performance when verified outcomes are available.
- **Controlled retraining workflow:** Evaluate candidate models using verified outcomes before considering a model update.

The private application is separate from this public repository. Its database connection, credentials, private code, and prediction records are not included here. It is a development/monitoring application and should not be treated as a fully production-hardened or clinically validated system.

## Dataset

The project uses the **CDC Diabetes Health Indicators** dataset from the UCI Machine Learning Repository.

| Dataset detail | Description |
|---|---|
| Records | 253,680 |
| Input features | 21 |
| Target variable | `Diabetes_binary` |
| Class 0 | No diabetes |
| Class 1 | Diabetes or prediabetes |

The target's positive class combines diabetes and prediabetes; it should not be interpreted as a confirmed diagnosis of diabetes for an individual.

**Dataset source:** https://archive.ics.uci.edu/dataset/891/cdc+diabetes+health+indicators

## Model Development

Three classification algorithms were evaluated:

- Logistic Regression
- Random Forest
- HistGradientBoosting

HistGradientBoosting was selected as the current model based on its overall evaluation results. The classification threshold was set to **0.25** following threshold analysis.

The dataset has an imbalanced target distribution: approximately 86.07% of records belong to class 0 and 13.93% to class 1. For that reason, accuracy was considered alongside precision, recall, F1-score, ROC-AUC, and PR-AUC.

## Model Performance

The selected HistGradientBoosting model was evaluated on a held-out test set.

| Metric | Result |
|---|---:|
| Accuracy | 81.75% |
| Precision | 39.40% |
| Recall | 57.58% |
| F1-score | 46.79% |
| ROC-AUC | 83.00% |
| PR-AUC | 43.20% |

### Understanding the decision threshold

The model uses a threshold of 0.25 to convert predicted probabilities into class predictions. At this threshold, the evaluation results include 57.58% recall and 39.40% precision.

This represents a trade-off between identifying positive-class records and limiting false-positive predictions. The threshold is a modelling choice for this dataset, not a clinically established cutoff.

## Evaluation Limitations

These metrics describe performance on the held-out dataset. They do not establish how the model will perform on a different population or in a real-world healthcare setting.

The dataset's positive class represents diabetes or prediabetes, and the model's output is a statistical classification rather than a medical diagnosis. Independent validation and appropriately verified outcomes would be needed to assess performance beyond the original evaluation dataset.

The private monitoring and retraining workflow is designed to use independently verified outcomes. Model-generated predictions must not be treated as ground-truth labels for retraining.

## Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- Streamlit
- PostgreSQL
- Neon
- Joblib

## Run the Public Demo Locally

Clone the repository:

```bash
git clone https://github.com/Jud-kizz/diabetes-prediction-demo.git
cd diabetes-prediction-demo
```

Install the dependencies:

```bash
pip install -r requirements.txt
```

Start the Streamlit application:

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

## Important Notice

This project is an educational and technical demonstration. It is **not a clinically validated diagnostic system**. Do not use its predictions to diagnose a medical condition, make treatment decisions, or replace advice from a qualified healthcare professional.

## Author

**Judah Anuulopo**

- GitHub: https://github.com/Jud-kizz
- LinkedIn: https://linkedin.com/in/anuulopojudah
