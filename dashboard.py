import streamlit as st
import pandas as pd
import joblib
import xgboost as xgb
import os

from scripts.feature_engineering import create_real_time_features

# ---------------------------
# CONFIG
# ---------------------------
st.set_page_config(page_title="Fraud Detection Dashboard", layout="wide")

st.title("📊 Fraud Detection Dashboard (CSV Mode)")
st.caption("Upload a dataset to detect fraudulent transactions")

# ---------------------------
# LOAD MODEL & PREPROCESSOR
# ---------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

MODEL_PATH = os.path.join(BASE_DIR, "models", "fraud_detection_model.json")
PREPROCESSOR_PATH = os.path.join(BASE_DIR, "models", "preprocessor.joblib")

@st.cache_resource
def load_model():
    model = xgb.XGBClassifier()
    model.load_model(MODEL_PATH)
    preprocessor = joblib.load(PREPROCESSOR_PATH)
    return model, preprocessor

model, preprocessor = load_model()

# ---------------------------
# FILE UPLOAD
# ---------------------------
uploaded_file = st.file_uploader("Upload CSV File", type=["csv"])

if uploaded_file is not None:

    df = pd.read_csv(uploaded_file)

# REMOVE column
    if "isFlaggedFraud" in df.columns:
         df = df.drop(columns=["isFlaggedFraud"])

    st.subheader("📄 Uploaded Data")
    st.dataframe(df)

    # ---------------------------
    # PROCESS DATA
    # ---------------------------
    processed_rows = []

    for _, row in df.iterrows():

        row_dict = row.to_dict()

        features = create_real_time_features(row_dict)
        features_df = pd.DataFrame([features])

        processed = preprocessor.transform(features_df)

        prob = model.predict_proba(processed)[0][1]

        prediction = "FRAUD 🚨" if prob >= 0.5 else "NOT FRAUD ✅"

        processed_rows.append({
            "type": row_dict["type"],
            "amount": row_dict["amount"],
            "fraud_probability": round(prob, 4),
            "prediction": prediction
        })

    result_df = pd.DataFrame(processed_rows)

    # ---------------------------
    # OUTPUT
    # ---------------------------
    st.subheader("🚨 Prediction Results")
    st.dataframe(result_df, use_container_width=True)

    # ---------------------------
    # METRICS
    # ---------------------------
    total = len(result_df)
    fraud_count = len(result_df[result_df["prediction"] == "FRAUD 🚨"])

    col1, col2 = st.columns(2)
    col1.metric("Total Transactions", total)
    col2.metric("Fraud Detected", fraud_count)

    # ---------------------------
    # VISUALIZATION
    # ---------------------------
    st.subheader("📊 Fraud Distribution")
    st.bar_chart(result_df["prediction"].value_counts())