import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Diagnostic Risk Classifier", layout="centered")
st.title("Diagnostic Risk Classifier")
st.caption("End-to-End Scikit-Learn Pipeline + Streamlit Web App")

@st.cache_resource
def load_artifact():
    return joblib.load("Projects/01-ML-Risk-Classifier/model.joblib")

artifact = load_artifact()
pipeline = artifact["pipeline"]
features = artifact["features"]
stats = artifact["stats"]

st.sidebar.header("Input Diagnostic Measurements")
inputs = {}
for feat in features:
    min_val = float(stats.loc["min", feat])
    max_val = float(stats.loc["max", feat])
    mean_val = float(stats.loc["mean", feat])
    inputs[feat] = st.sidebar.slider(
        feat.title(), min_value=min_val, max_value=max_val, value=mean_val
    )

input_df = pd.DataFrame([inputs])
pred = pipeline.predict(input_df)[0]
probs = pipeline.predict_proba(input_df)[0]

st.subheader("Prediction Result")
if pred == 0:
    st.error(f"High Risk (Malignant) — Confidence: {probs[0]:.1%}")
else:
    st.success(f"Low Risk (Benign) — Confidence: {probs[1]:.1%}")

col1, col2 = st.columns(2)
col1.metric("High Risk Probability", f"{probs[0]:.1%}")
col2.metric("Low Risk Probability", f"{probs[1]:.1%}")

st.subheader("Selected Feature Values")
st.dataframe(input_df, width='stretch')
