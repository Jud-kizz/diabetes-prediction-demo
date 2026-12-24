
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st


# =========================================================
# 1. PAGE CONFIGURATION
# =========================================================

st.set_page_config(
    page_title="Diabetes Risk Prediction",
    page_icon="ðŸ©º",
    layout="wide",
    initial_sidebar_state="expanded"
)

BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = (
    BASE_DIR
    / "models"
    / "histgradientboosting_final.joblib"
)


# =========================================================
# 2. MODEL CONFIGURATION
# =========================================================

FEATURE_NAMES = [
    "HighBP",
    "HighChol",
    "CholCheck",
    "BMI",
    "Smoker",
    "Stroke",
    "HeartDiseaseorAttack",
    "PhysActivity",
    "Fruits",
    "Veggies",
    "HvyAlcoholConsump",
    "AnyHealthcare",
    "NoDocbcCost",
    "GenHlth",
    "MentHlth",
    "PhysHlth",
    "DiffWalk",
    "Sex",
    "Age",
    "Education",
    "Income"
]

BINARY_FEATURES = [
    "HighBP",
    "HighChol",
    "CholCheck",
    "Smoker",
    "Stroke",
    "HeartDiseaseorAttack",
    "PhysActivity",
    "Fruits",
    "Veggies",
    "HvyAlcoholConsump",
    "AnyHealthcare",
    "NoDocbcCost",
    "DiffWalk",
    "Sex"
]


@st.cache_resource
def load_model():

    artifact = joblib.load(MODEL_PATH)

    required_keys = {
        "model",
        "threshold",
        "features",
        "model_name"
    }

    missing_keys = required_keys.difference(artifact.keys())

    if missing_keys:
        raise ValueError(
            f"Model artifact is missing: {missing_keys}"
        )

    if artifact["features"] != FEATURE_NAMES:
        raise ValueError(
            "The model feature order does not match "
            "the application's feature definitions."
        )

    return artifact


try:
    model_package = load_model()

    model = model_package["model"]
    threshold = float(model_package["threshold"])
    model_name = model_package["model_name"]

except Exception as error:

    st.error(f"Unable to load the CDC model: {error}")
    st.stop()


# =========================================================
# 3. CATEGORY LABELS
# =========================================================

AGE_LABELS = {
    1: "18â€“24",
    2: "25â€“29",
    3: "30â€“34",
    4: "35â€“39",
    5: "40â€“44",
    6: "45â€“49",
    7: "50â€“54",
    8: "55â€“59",
    9: "60â€“64",
    10: "65â€“69",
    11: "70â€“74",
    12: "75â€“79",
    13: "80 or older"
}

EDUCATION_LABELS = {
    1: "Never attended school or kindergarten",
    2: "Grades 1â€“8",
    3: "Grades 9â€“11",
    4: "Grade 12 or GED",
    5: "College 1â€“3 years",
    6: "College 4 years or more"
}

INCOME_LABELS = {
    1: "Less than $10,000",
    2: "$10,000â€“$14,999",
    3: "$15,000â€“$19,999",
    4: "$20,000â€“$24,999",
    5: "$25,000â€“$34,999",
    6: "$35,000â€“$49,999",
    7: "$50,000â€“$74,999",
    8: "$75,000 or more"
}

GENERAL_HEALTH_LABELS = {
    1: "Excellent",
    2: "Very good",
    3: "Good",
    4: "Fair",
    5: "Poor"
}


# =========================================================
# 4. INPUT VALIDATION
# =========================================================

def validate_features(data):

    errors = []

    missing = [
        column for column in FEATURE_NAMES
        if column not in data.columns
    ]

    if missing:
        return [
            f"Missing required columns: {', '.join(missing)}"
        ]

    data = data[FEATURE_NAMES].copy()

    for column in FEATURE_NAMES:

        data[column] = pd.to_numeric(
            data[column],
            errors="coerce"
        )

    if data.isnull().any().any():

        errors.append(
            "The input contains missing or non-numeric values."
        )

    if not np.isfinite(data.to_numpy(dtype=float)).all():

        errors.append(
            "The input contains infinite or invalid numeric values."
        )

    if errors:
        return errors

    for column in BINARY_FEATURES:

        if not data[column].isin([0, 1]).all():

            errors.append(
                f"{column} must contain only 0 or 1."
            )

    ranges = {
        "BMI": (12, 98),
        "GenHlth": (1, 5),
        "MentHlth": (0, 30),
        "PhysHlth": (0, 30),
        "Age": (1, 13),
        "Education": (1, 6),
        "Income": (1, 8)
    }

    for column, (minimum, maximum) in ranges.items():

        if not data[column].between(
            minimum, maximum
        ).all():

            errors.append(
                f"{column} must be between "
                f"{minimum} and {maximum}."
            )

    return errors


# =========================================================
# 5. PREDICTION FUNCTION
# =========================================================

def generate_predictions(data):

    errors = validate_features(data)

    if errors:
        raise ValueError(" ".join(errors))

    input_data = data[FEATURE_NAMES].copy()

    probabilities = model.predict_proba(
        input_data
    )[:, 1]

    predictions = (
        probabilities >= threshold
    ).astype(int)

    results = input_data.copy()

    results["Predicted_Probability"] = probabilities
    results["Predicted_Class"] = predictions

    results["Predicted_Label"] = [
        (
            "Positive class (diabetes or prediabetes)"
            if value == 1
            else "Negative class"
        )
        for value in predictions
    ]

    results["Decision_Threshold"] = threshold

    return results


# =========================================================
# 6. SAMPLE CSV
# =========================================================

def create_sample_csv():

    sample = {
        "HighBP": 1,
        "HighChol": 1,
        "CholCheck": 1,
        "BMI": 28,
        "Smoker": 0,
        "Stroke": 0,
        "HeartDiseaseorAttack": 0,
        "PhysActivity": 1,
        "Fruits": 1,
        "Veggies": 1,
        "HvyAlcoholConsump": 0,
        "AnyHealthcare": 1,
        "NoDocbcCost": 0,
        "GenHlth": 3,
        "MentHlth": 2,
        "PhysHlth": 3,
        "DiffWalk": 0,
        "Sex": 1,
        "Age": 8,
        "Education": 5,
        "Income": 6
    }

    return pd.DataFrame(
        [sample],
        columns=FEATURE_NAMES
    )


# =========================================================
# 7. STYLING
# =========================================================

st.markdown(
    """
    <style>
        .block-container {
            padding-top: 2rem;
            padding-bottom: 3rem;
            max-width: 1200px;
        }

        .main-title {
            font-size: 2.2rem;
            font-weight: 750;
            margin-bottom: 0.2rem;
        }

        .subtitle {
            color: #808080;
            font-size: 1rem;
            margin-bottom: 1.5rem;
        }

        .result-card {
            padding: 22px;
            border-radius: 12px;
            border: 1px solid rgba(128,128,128,0.25);
            margin-top: 15px;
            margin-bottom: 15px;
        }

        .result-number {
            font-size: 2.5rem;
            font-weight: 750;
        }
    </style>
    """,
    unsafe_allow_html=True
)


# =========================================================
# 8. SIDEBAR
# =========================================================

with st.sidebar:

    st.title("A Diabetes Prediction System")

    st.caption("CDC Diabetes Health Indicators")

    st.divider()

    st.subheader("Model information")

    st.write(f"**Algorithm:** {model_name}")
    st.write("**Version:** cdc-v1.0")
    st.write("**Features:** 21")
    st.write(f"**Threshold:** {threshold:.2f}")

    st.divider()

    st.subheader("Model performance")

    st.metric("Test Accuracy", "81.75%")
    st.metric("Test ROC-AUC", "83.00%")
    st.metric("Test Recall", "57.58%")
    st.metric("Test F1-score", "46.79%")

    st.divider()


# =========================================================
# 9. MAIN HEADER
# =========================================================

st.markdown(
    '<div class="main-title">'
    'Diabetes Risk Prediction System'
    '</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">'
    'Individual assessment and CSV batch prediction '
    'using machine learning.'
    '</div>',
    unsafe_allow_html=True
)

page = st.radio(
    "Application section",
    [
        "Individual Prediction",
        "Batch Prediction",
        "Model Information"
    ],
    horizontal=True,
    label_visibility="collapsed"
)


# =========================================================
# 10. INDIVIDUAL PREDICTION
# =========================================================

if page == "Individual Prediction":

    st.header("Individual Prediction")

    with st.form("public_prediction_form"):

        col1, col2 = st.columns(2)

        with col1:

            st.subheader("Health indicators")

            high_bp = st.selectbox(
                "High blood pressure", [0, 1],
                format_func=lambda x: "No" if x == 0 else "Yes"
            )

            high_chol = st.selectbox(
                "High cholesterol", [0, 1],
                format_func=lambda x: "No" if x == 0 else "Yes"
            )

            chol_check = st.selectbox(
                "Cholesterol check within 5 years", [0, 1],
                format_func=lambda x: "No" if x == 0 else "Yes"
            )

            bmi = st.number_input(
                "Body Mass Index (BMI)",
                min_value=12,
                max_value=98,
                value=28
            )

            smoker = st.selectbox(
                "Smoked at least 100 cigarettes in lifetime",
                [0, 1],
                format_func=lambda x: "No" if x == 0 else "Yes"
            )

            stroke = st.selectbox(
                "History of stroke", [0, 1],
                format_func=lambda x: "No" if x == 0 else "Yes"
            )

            heart_disease = st.selectbox(
                "Coronary heart disease or heart attack",
                [0, 1],
                format_func=lambda x: "No" if x == 0 else "Yes"
            )

            phys_activity = st.selectbox(
                "Physical activity outside regular work",
                [0, 1],
                format_func=lambda x: "No" if x == 0 else "Yes"
            )

            fruits = st.selectbox(
                "Consume fruit one or more times per day",
                [0, 1],
                format_func=lambda x: "No" if x == 0 else "Yes"
            )

            veggies = st.selectbox(
                "Consume vegetables one or more times per day",
                [0, 1],
                format_func=lambda x: "No" if x == 0 else "Yes"
            )

            heavy_alcohol = st.selectbox(
                "Heavy alcohol consumption",
                [0, 1],
                format_func=lambda x: "No" if x == 0 else "Yes"
            )

        with col2:

            st.subheader("Additional indicators")

            healthcare = st.selectbox(
                "Have any healthcare coverage",
                [0, 1],
                format_func=lambda x: "No" if x == 0 else "Yes"
            )

            no_doc_cost = st.selectbox(
                "Could not see a doctor due to cost",
                [0, 1],
                format_func=lambda x: "No" if x == 0 else "Yes"
            )

            gen_health = st.selectbox(
                "General health",
                list(GENERAL_HEALTH_LABELS.keys()),
                format_func=lambda x: GENERAL_HEALTH_LABELS[x]
            )

            ment_health = st.number_input(
                "Days of poor mental health in past 30 days",
                min_value=0,
                max_value=30,
                value=0
            )

            phys_health = st.number_input(
                "Days of poor physical health in past 30 days",
                min_value=0,
                max_value=30,
                value=0
            )

            diff_walk = st.selectbox(
                "Serious difficulty walking or climbing stairs",
                [0, 1],
                format_func=lambda x: "No" if x == 0 else "Yes"
            )

            sex = st.selectbox(
                "Sex category in dataset",
                [0, 1],
                format_func=lambda x: "Female" if x == 0 else "Male"
            )

            age = st.selectbox(
                "Age category",
                list(AGE_LABELS.keys()),
                format_func=lambda x: AGE_LABELS[x]
            )

            education = st.selectbox(
                "Education level",
                list(EDUCATION_LABELS.keys()),
                format_func=lambda x: EDUCATION_LABELS[x]
            )

            income = st.selectbox(
                "Annual household income category",
                list(INCOME_LABELS.keys()),
                format_func=lambda x: INCOME_LABELS[x]
            )

        submitted = st.form_submit_button(
            "Generate Prediction",
            type="primary",
            width='stretch'
        )

    if submitted:

        input_values = {
            "HighBP": high_bp,
            "HighChol": high_chol,
            "CholCheck": chol_check,
            "BMI": bmi,
            "Smoker": smoker,
            "Stroke": stroke,
            "HeartDiseaseorAttack": heart_disease,
            "PhysActivity": phys_activity,
            "Fruits": fruits,
            "Veggies": veggies,
            "HvyAlcoholConsump": heavy_alcohol,
            "AnyHealthcare": healthcare,
            "NoDocbcCost": no_doc_cost,
            "GenHlth": gen_health,
            "MentHlth": ment_health,
            "PhysHlth": phys_health,
            "DiffWalk": diff_walk,
            "Sex": sex,
            "Age": age,
            "Education": education,
            "Income": income
        }

        input_data = pd.DataFrame(
            [input_values],
            columns=FEATURE_NAMES
        )

        try:

            results = generate_predictions(input_data)

            probability = float(
                results["Predicted_Probability"].iloc[0]
            )

            prediction = int(
                results["Predicted_Class"].iloc[0]
            )

            st.divider()

            st.subheader("Prediction Results")

            result_col1, result_col2 = st.columns(2)

            with result_col1:

                st.markdown(
                    '<div class="result-card">',
                    unsafe_allow_html=True
                )

                st.caption("POSITIVE-CLASS PROBABILITY")

                st.markdown(
                    f'<div class="result-number">'
                    f'{probability * 100:.2f}%</div>',
                    unsafe_allow_html=True
                )

                st.progress(probability)

                st.caption(
                    f"Decision threshold: {threshold:.2f}"
                )

                st.markdown(
                    "</div>",
                    unsafe_allow_html=True
                )

            with result_col2:

                st.markdown(
                    '<div class="result-card">',
                    unsafe_allow_html=True
                )

                st.caption("MODEL CLASSIFICATION")

                if prediction == 1:

                    st.error(
                        "Positive class "
                        "(diabetes or prediabetes)"
                    )

                else:

                    st.success("Negative class")

                st.markdown(
                    "</div>",
                    unsafe_allow_html=True
                )

            with st.expander("View submitted measurements"):

                st.dataframe(
                    input_data,
                    width='stretch'
                )

        except Exception as error:

            st.error(f"Prediction failed: {error}")


# =========================================================
# 11. CSV BATCH PREDICTION
# =========================================================

elif page == "Batch Prediction":

    st.header("CSV Batch Prediction")

    st.write(
        "Upload a CSV containing the 21 CDC model features "
        "to generate predictions for multiple records."
    )

    sample_data = create_sample_csv()

    st.download_button(
        "Download Sample CSV",
        data=sample_data.to_csv(index=False).encode("utf-8"),
        file_name="cdc_diabetes_sample.csv",
        mime="text/csv"
    )

    uploaded_file = st.file_uploader(
        "Upload CSV file",
        type=["csv"]
    )

    if uploaded_file is not None:

        try:

            if uploaded_file.size > 10 * 1024 * 1024:
                raise ValueError(
                    "File is too large. Maximum size is 10 MB."
                )

            batch_data = pd.read_csv(uploaded_file)

            st.write(
                f"Uploaded records: {len(batch_data):,}"
            )

            if len(batch_data) == 0:
                raise ValueError("The uploaded CSV is empty.")

            if len(batch_data) > 10000:
                raise ValueError(
                    "Maximum supported batch size is 10,000 records."
                )

            errors = validate_features(batch_data)

            if errors:
                raise ValueError(" ".join(errors))

            st.dataframe(
                batch_data.head(10),
                width='stretch'
            )

            if st.button(
                "Generate Batch Predictions",
                type="primary"
            ):

                with st.spinner("Generating predictions..."):

                    results = generate_predictions(batch_data)

                positive_count = int(
                    (results["Predicted_Class"] == 1).sum()
                )

                negative_count = int(
                    (results["Predicted_Class"] == 0).sum()
                )

                col1, col2, col3 = st.columns(3)

                col1.metric(
                    "Total records",
                    f"{len(results):,}"
                )

                col2.metric(
                    "Positive class",
                    f"{positive_count:,}"
                )

                col3.metric(
                    "Negative class",
                    f"{negative_count:,}"
                )

                st.subheader("Prediction Results")

                st.dataframe(
                    results,
                    width='stretch'
                )

                csv_output = results.to_csv(
                    index=False
                ).encode("utf-8")

                st.download_button(
                    "Download Prediction Results",
                    data=csv_output,
                    file_name="cdc_batch_predictions.csv",
                    mime="text/csv"
                )

        except Exception as error:

            st.error(f"Batch prediction failed: {error}")


# =========================================================
# 12. MODEL INFORMATION
# =========================================================

elif page == "Model Information":

    st.header("Model Information")

    st.write(f"**Algorithm:** {model_name}")
    st.write("**Dataset:** CDC Diabetes Health Indicators")
    st.write("**Input features:** 21")
    st.write(f"**Decision threshold:** {threshold:.2f}")

    st.subheader("Evaluation metrics")

    metrics = pd.DataFrame({
        "Metric": [
            "Accuracy",
            "Precision",
            "Recall",
            "F1-score",
            "ROC-AUC",
            "PR-AUC"
        ],
        "Value": [
            "81.75%",
            "39.40%",
            "57.58%",
            "46.79%",
            "83.00%",
            "43.20%"
        ]
    })

    st.dataframe(
        metrics,
        hide_index=True,
        width='stretch'
    )

    st.caption(
        "Evaluation results are from the held-out test set "
        "at the selected 0.25 decision threshold."
    )

    st.info(
        "The positive class represents diabetes or prediabetes "
        "in the source dataset. This model is a research "
        "demonstration, not a medical diagnosis."
    )

