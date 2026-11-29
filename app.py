
import streamlit as st
import joblib
import pandas as pd
from sklearn.datasets import load_breast_cancer

# Load saved model
model = joblib.load("model.pkl")

# Load feature information
data = load_breast_cancer()
feature_names = data.feature_names

st.set_page_config(
    page_title="Breast Cancer Prediction",
    page_icon="🔬",
    layout="wide"
)

st.title("Breast Cancer Prediction System")

st.write(
    "Enter the 30 numerical features to generate "
    "a prediction using the trained ML model."
)

st.warning(
    "Educational demonstration only. "
    "This application is not a medical diagnostic tool."
)

input_data = {}

# Create input form
with st.form("prediction_form"):

    st.subheader("Enter Feature Values")

    col1, col2 = st.columns(2)

    for i, feature in enumerate(feature_names):

        default_value = float(data.data[:, i].mean())

        with (col1 if i % 2 == 0 else col2):

            input_data[feature] = st.number_input(
                feature,
                value=default_value,
                format="%.5f"
            )

    submitted = st.form_submit_button(
        "Predict",
        use_container_width=True
    )

# Make prediction
if submitted:

    input_df = pd.DataFrame(
        [input_data],
        columns=feature_names
    )

    prediction = model.predict(input_df)[0]

    probabilities = model.predict_proba(input_df)[0]

    probability_map = dict(
        zip(model.classes_, probabilities)
    )

    st.subheader("Prediction Result")

    if prediction == 0:
        st.error("Prediction: Malignant")
    else:
        st.success("Prediction: Benign")

    st.write(
        "Malignant Probability:",
        f"{probability_map[0] * 100:.2f}%"
    )

    st.write(
        "Benign Probability:",
        f"{probability_map[1] * 100:.2f}%"
    )
