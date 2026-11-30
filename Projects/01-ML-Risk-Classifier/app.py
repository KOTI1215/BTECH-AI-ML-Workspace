from datetime import datetime
from pathlib import Path
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

MODEL_PATH = Path("Projects/01-ML-Risk-Classifier/model.joblib")

st.set_page_config(
    page_title="CellMorphix | Breast Tumor Risk Triage",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
        .block-container { padding-top: 1.8rem; padding-bottom: 2rem; }
        .hero-banner {
            background: linear-gradient(120deg, #111827 0%, #1e293b 60%, #0f766e 100%);
            padding: 1.6rem 2rem;
            border-radius: 10px;
            color: #f8fafc;
            margin-bottom: 1.4rem;
            border: 1px solid #334155;
        }
        .hero-banner h1 {
            margin: 0;
            font-size: 1.85rem;
            font-weight: 700;
            letter-spacing: -0.02em;
        }
        .hero-banner p {
            margin: 0.45rem 0 0 0;
            color: #cbd5e1;
            font-size: 0.95rem;
        }
        .status-high {
            background-color: #fef2f2;
            border: 1px solid #fecaca;
            border-left: 5px solid #b91c1c;
            padding: 1.15rem 1.35rem;
            border-radius: 8px;
            color: #7f1d1d;
        }
        .status-low {
            background-color: #f0fdf4;
            border: 1px solid #bbf7d0;
            border-left: 5px solid #15803d;
            padding: 1.15rem 1.35rem;
            border-radius: 8px;
            color: #14532d;
        }
        .status-title {
            font-size: 1.1rem;
            font-weight: 700;
            margin-bottom: 0.3rem;
        }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def load_model_bundle():
    return joblib.load(MODEL_PATH)


def render_radar_chart(patient_norm: list[float], benign_norm: list[float], labels: list[str]):
    num_vars = len(labels)
    angles = np.linspace(0, 2 * np.pi, num_vars, endpoint=False).tolist()
    patient_vals = patient_norm + [patient_norm[0]]
    benign_vals = benign_norm + [benign_norm[0]]
    angles += angles[:1]

    fig, ax = plt.subplots(figsize=(5.2, 4.4), subplot_kw=dict(polar=True))
    fig.patch.set_facecolor("white")

    ax.plot(angles, benign_vals, color="#0f766e", linewidth=1.8, linestyle="--", label="Benign Cohort Mean")
    ax.fill(angles, benign_vals, color="#0f766e", alpha=0.10)

    ax.plot(angles, patient_vals, color="#1d4ed8", linewidth=2.2, label="Current Sample")
    ax.fill(angles, patient_vals, color="#1d4ed8", alpha=0.20)

    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(labels, fontsize=8.5, color="#1e293b", fontweight="medium")
    ax.set_ylim(0, 1)
    ax.set_yticks([0.25, 0.5, 0.75])
    ax.set_yticklabels(["25%", "50%", "75%"], fontsize=7.5, color="#64748b")
    ax.grid(color="#cbd5e1", linestyle=":", linewidth=0.8)
    ax.spines["polar"].set_color("#cbd5e1")
    ax.legend(loc="upper right", bbox_to_anchor=(1.28, 1.12), frameon=False, fontsize=8.5)
    plt.tight_layout()
    return fig


def render_importance_chart(importances: pd.Series):
    fig, ax = plt.subplots(figsize=(5.4, 4.0))
    fig.patch.set_facecolor("white")
    clean_labels = [idx.replace("mean ", "").title() for idx in importances.index]
    bars = ax.barh(clean_labels, importances.values, color="#1e3a8a", height=0.55)

    ax.set_xlabel("Relative Gini Importance", fontsize=9, color="#334155")
    ax.set_xlim(0, max(importances.values) * 1.18)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#cbd5e1")
    ax.spines["bottom"].set_color("#cbd5e1")
    ax.tick_params(colors="#1e293b", labelsize=9)
    ax.grid(axis="x", linestyle="--", alpha=0.4, color="#cbd5e1")

    for bar in bars:
        width = bar.get_width()
        ax.text(
            width + 0.006,
            bar.get_y() + bar.get_height() / 2,
            f"{width:.3f}",
            va="center",
            fontsize=8.5,
            color="#1e293b",
        )

    plt.tight_layout()
    return fig


bundle = load_model_bundle()
pipeline = bundle["pipeline"]
features = bundle["features"]
stats = bundle["summary_stats"]
baselines = bundle["class_baselines"]
importances = bundle["feature_importances"]
metrics = bundle["metrics"]

st.markdown(
    """
    <div class="hero-banner">
        <h1>CellMorphix — Breast Tumor Morphology Risk Triage</h1>
        <p>Fine-Needle Aspirate (FNA) Cytology Classifier • Random Forest Pipeline • Cohort Deviation Analytics</p>
    </div>
    """,
    unsafe_allow_html=True,
)

m1, m2, m3, m4 = st.columns(4)
m1.metric("Holdout Test Accuracy", f"{metrics['test_accuracy']:.2%}", "Stratified 20% Test")
m2.metric("ROC-AUC Score", f"{metrics['roc_auc']:.3f}", f"5-Fold CV: {metrics['cv_auc_mean']:.3f}")
m3.metric("Malignant Sensitivity", f"{metrics['malignant_recall']:.2%}", "Recall on High-Risk")
m4.metric("Reference Cohort", f"{metrics['total_samples']} Biopsies", "6 Nuclear Features")

st.divider()

for feat in features:
    if feat not in st.session_state:
        st.session_state[feat] = float(stats.loc["mean", feat])

st.sidebar.subheader("Reference Case Presets")
p_col1, p_col2 = st.sidebar.columns(2)
if p_col1.button("Malignant Profile", width="stretch"):
    for feat in features:
        st.session_state[feat] = float(baselines.loc[0, feat])
if p_col2.button("Benign Profile", width="stretch"):
    for feat in features:
        st.session_state[feat] = float(baselines.loc[1, feat])
if st.sidebar.button("Reset to Cohort Average", width="stretch"):
    for feat in features:
        st.session_state[feat] = float(stats.loc["mean", feat])

st.sidebar.divider()
st.sidebar.subheader("Cell Nucleus Measurements")
user_inputs = {}
for feat in features:
    user_inputs[feat] = st.sidebar.slider(
        label=feat.title(),
        min_value=float(stats.loc["min", feat]),
        max_value=float(stats.loc["max", feat]),
        key=feat,
    )

sample_df = pd.DataFrame([user_inputs])
prediction = int(pipeline.predict(sample_df)[0])
probabilities = pipeline.predict_proba(sample_df)[0]
malignant_prob = float(probabilities[0])
benign_prob = float(probabilities[1])

tab_single, tab_explain, tab_batch = st.tabs(
    ["Single Case Assessment", "Morphology & Model Explainability", "Batch CSV Triage"]
)

with tab_single:
    col_left, col_right = st.columns([1.15, 1])

    with col_left:
        st.subheader("Triage Classification")
        if prediction == 0:
            st.markdown(
                f"""
                <div class="status-high">
                    <div class="status-title">ELEVATED RISK — Malignant Morphology Pattern</div>
                    <div>Model estimates a <strong>{malignant_prob:.1%}</strong> probability of malignancy. Flagged for priority pathology review.</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                f"""
                <div class="status-low">
                    <div class="status-title">LOW RISK — Benign Morphology Pattern</div>
                    <div>Model estimates a <strong>{benign_prob:.1%}</strong> probability of benign cytology. Measurements align with healthy baseline ranges.</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        st.write("")
        prob_col1, prob_col2 = st.columns(2)
        prob_col1.metric("Malignant Probability", f"{malignant_prob:.1%}")
        prob_col2.metric("Benign Probability", f"{benign_prob:.1%}")

        st.caption("Malignancy Risk Score Scale")
        st.progress(malignant_prob)

        st.write("")
        st.subheader("Cohort Deviation Table")
        comparison_rows = []
        for feat in features:
            val = user_inputs[feat]
            benign_ref = float(baselines.loc[1, feat])
            pct_diff = ((val - benign_ref) / benign_ref) * 100
            comparison_rows.append(
                {
                    "Feature": feat.title(),
                    "Sample": round(val, 4),
                    "Benign Mean": round(benign_ref, 4),
                    "Malignant Mean": round(float(baselines.loc[0, feat]), 4),
                    "Vs. Benign": f"{pct_diff:+.1f}%",
                }
            )
        st.dataframe(pd.DataFrame(comparison_rows), width="stretch", hide_index=True)

    with col_right:
        st.subheader("Nuclear Morphology Radar")
        st.caption("Normalized 0–100% scale comparing current sample against benign baseline")
        norm_sample = [
            (user_inputs[f] - stats.loc["min", f]) / (stats.loc["max", f] - stats.loc["min", f])
            for f in features
        ]
        norm_benign = [
            (baselines.loc[1, f] - stats.loc["min", f]) / (stats.loc["max", f] - stats.loc["min", f])
            for f in features
        ]
        radar_labels = [f.replace("mean ", "").title() for f in features]
        radar_fig = render_radar_chart(norm_sample, norm_benign, radar_labels)
        st.pyplot(radar_fig, width="stretch")

        report_content = (
            f"CELLMORPHIX CYTOLOGY TRIAGE SUMMARY\n"
            f"Timestamp: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n"
            f"==================================================\n"
            f"Result: {'HIGH RISK (Malignant Profile)' if prediction == 0 else 'LOW RISK (Benign Profile)'}\n"
            f"Malignant Probability: {malignant_prob:.2%}\n"
            f"Benign Probability:    {benign_prob:.2%}\n\n"
            f"MEASURED PARAMETERS:\n"
            + "\n".join([f"  - {f.title()}: {user_inputs[f]:.4f}" for f in features])
            + "\n==================================================\n"
            f"Note: Research and educational decision-support prototype.\n"
        )
        st.download_button(
            label="Export Case Summary (.txt)",
            data=report_content,
            file_name="cellmorphix_case_summary.txt",
            mime="text/plain",
            width="stretch",
        )

with tab_explain:
    exp_left, exp_right = st.columns([1.1, 1])
    with exp_left:
        st.subheader("Feature Contribution Weights")
        st.caption("Gini importance derived from the 200-tree Random Forest classifier")
        imp_fig = render_importance_chart(importances)
        st.pyplot(imp_fig, width="stretch")

    with exp_right:
        st.subheader("Model Architecture & Validation Notes")
        st.markdown(
            """
            * **Dataset:** UCI Breast Cancer Wisconsin (Diagnostic) dataset derived from digitized fine-needle aspirate (FNA) images.
            * **Preprocessing:** `StandardScaler` fitted strictly inside a scikit-learn `Pipeline` on the training split to prevent data leakage.
            * **Estimator:** `RandomForestClassifier` (`n_estimators=200`, `max_depth=8`, `min_samples_split=4`) tuned to balance precision and malignant recall.
            * **Validation Protocol:** 80/20 stratified holdout test split paired with 5-fold stratified cross-validation.
            """
        )

with tab_batch:
    st.subheader("Batch Sample Screening")
    st.write("Upload a CSV containing the 6 required nuclear measurements to run vectorized predictions across multiple samples.")

    template_df = pd.DataFrame(
        [
            baselines.loc[1].round(4).to_dict(),
            baselines.loc[0].round(4).to_dict(),
            stats.loc["mean"].round(4).to_dict(),
        ]
    )
    st.download_button(
        label="Download Sample Input CSV",
        data=template_df.to_csv(index=False),
        file_name="cellmorphix_batch_template.csv",
        mime="text/csv",
    )

    uploaded = st.file_uploader("Select CSV File", type=["csv"])
    if uploaded is not None:
        batch_input = pd.read_csv(uploaded)
        missing_cols = [col for col in features if col not in batch_input.columns]
        if missing_cols:
            st.error(f"Uploaded file is missing required columns: {', '.join(missing_cols)}")
        else:
            preds = pipeline.predict(batch_input[features])
            probs = pipeline.predict_proba(batch_input[features])[:, 0]
            scored = batch_input.copy()
            scored.insert(0, "Triage_Label", ["High Risk" if p == 0 else "Low Risk" for p in preds])
            scored.insert(1, "Malignant_Prob", [round(float(pr), 4) for pr in probs])

            st.success(f"Scored {len(scored)} rows.")
            st.dataframe(scored, width="stretch")
            st.download_button(
                label="Download Scored CSV",
                data=scored.to_csv(index=False),
                file_name="cellmorphix_batch_results.csv",
                mime="text/csv",
            )
