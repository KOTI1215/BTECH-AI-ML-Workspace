from pathlib import Path
import joblib
import pandas as pd
import streamlit as st
from src.analytics import build_deviation_table, compute_sensitivity_sweep, format_case_report
from src.charts import plot_feature_importance, plot_morphology_radar, plot_sensitivity_curve

MODEL_PATH = Path("Projects/01-ML-Risk-Classifier/model.joblib")

st.set_page_config(
    page_title="CellMorphix | Cytology Risk Triage",
    page_icon=":material/biotech:",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
        .block-container { padding-top: 1.6rem; padding-bottom: 2rem; }
        .hero-card {
            background: linear-gradient(125deg, #0f172a 0%, #1e293b 55%, #115e59 100%);
            padding: 1.5rem 2rem;
            border-radius: 12px;
            color: #f8fafc;
            border: 1px solid #334155;
            margin-bottom: 1.25rem;
        }
        .hero-card h1 {
            margin: 0;
            font-size: 1.8rem;
            font-weight: 700;
            letter-spacing: -0.02em;
        }
        .hero-card p {
            margin: 0.4rem 0 0 0;
            color: #cbd5e1;
            font-size: 0.94rem;
        }
        .triage-high {
            background-color: #fef2f2;
            border: 1px solid #fecaca;
            border-left: 5px solid #b91c1c;
            padding: 1.15rem 1.35rem;
            border-radius: 8px;
            color: #7f1d1d;
        }
        .triage-low {
            background-color: #f0fdf4;
            border: 1px solid #bbf7d0;
            border-left: 5px solid #15803d;
            padding: 1.15rem 1.35rem;
            border-radius: 8px;
            color: #14532d;
        }
        .triage-heading {
            font-size: 1.08rem;
            font-weight: 700;
            margin-bottom: 0.25rem;
        }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def load_bundle():
    return joblib.load(MODEL_PATH)


bundle = load_bundle()
pipeline = bundle["pipeline"]
features = bundle["features"]
stats = bundle["summary_stats"]
baselines = bundle["class_baselines"]
importances = bundle["feature_importances"]
metrics = bundle["metrics"]

st.markdown(
    """
    <div class="hero-card">
        <h1>CellMorphix — Cytology Morphology Risk Triage</h1>
        <p>Fine-Needle Aspirate (FNA) Diagnostic Classifier • Sensitivity Simulation • Cohort Deviation Analytics</p>
    </div>
    """,
    unsafe_allow_html=True,
)

k1, k2, k3, k4 = st.columns(4)
k1.metric(
    "Holdout Accuracy",
    f"{metrics['test_accuracy']:.2%}",
    "20% Stratified Split",
    icon=":material/verified:",
    border=True,
)
k2.metric(
    "ROC-AUC Score",
    f"{metrics['roc_auc']:.3f}",
    f"5-Fold CV: {metrics['cv_auc_mean']:.3f}",
    icon=":material/monitoring:",
    border=True,
)
k3.metric(
    "Malignant Recall",
    f"{metrics['malignant_recall']:.2%}",
    "High-Risk Sensitivity",
    icon=":material/health_and_safety:",
    border=True,
)
k4.metric(
    "Reference Cohort",
    f"{metrics['total_samples']} Cases",
    "6 Nuclear Biomarkers",
    icon=":material/biotech:",
    border=True,
)

st.write("")

for feat in features:
    if feat not in st.session_state:
        st.session_state[feat] = float(stats.loc["mean", feat])
if "case_history" not in st.session_state:
    st.session_state["case_history"] = []

st.sidebar.markdown("### :material/patient_list: Case Metadata & Presets")
case_id = st.sidebar.text_input("Case Reference ID", value="FNA-2026-001")

p1, p2 = st.sidebar.columns(2)
if p1.button("Malignant", icon=":material/warning:", width="stretch"):
    for feat in features:
        st.session_state[feat] = float(baselines.loc[0, feat])
if p2.button("Benign", icon=":material/check_circle:", width="stretch"):
    for feat in features:
        st.session_state[feat] = float(baselines.loc[1, feat])

if st.sidebar.button("Reset Cohort Mean", icon=":material/restart_alt:", width="stretch"):
    for feat in features:
        st.session_state[feat] = float(stats.loc["mean", feat])

st.sidebar.divider()
st.sidebar.markdown("### :material/tune: Nuclear Measurements")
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

tab_triage, tab_sim, tab_batch, tab_history = st.tabs(
    [
        ":material/clinical_notes: Diagnostic Assessment",
        ":material/insights: Sensitivity & Explainability",
        ":material/upload_file: Batch CSV Triage",
        ":material/history: Logged Cases",
    ]
)

with tab_triage:
    col_l, col_r = st.columns([1.15, 1])

    with col_l:
        st.markdown("#### :material/stethoscope: Triage Outcome")
        if prediction == 0:
            st.markdown(
                f"""
                <div class="triage-high">
                    <div class="triage-heading">ELEVATED RISK — Malignant Morphology Pattern</div>
                    <div>Case <strong>{case_id}</strong> exhibits a <strong>{malignant_prob:.1%}</strong> probability of malignancy. Prioritized for specialist pathology review.</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                f"""
                <div class="triage-low">
                    <div class="triage-heading">LOW RISK — Benign Morphology Pattern</div>
                    <div>Case <strong>{case_id}</strong> exhibits a <strong>{benign_prob:.1%}</strong> probability of benign cytology. Measurements align with healthy baseline ranges.</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        st.write("")
        c_p1, c_p2 = st.columns(2)
        c_p1.metric("Malignant Probability", f"{malignant_prob:.1%}", border=True)
        c_p2.metric("Benign Probability", f"{benign_prob:.1%}", border=True)

        st.caption("Malignancy Probability Scale")
        st.progress(malignant_prob)

        st.write("")
        st.markdown("#### :material/table_chart: Cohort Baseline Comparison")
        dev_df = build_deviation_table(user_inputs, baselines, features)
        st.dataframe(dev_df, width="stretch", hide_index=True)

    with col_r:
        st.markdown("#### :material/radar: Nuclear Morphology Profile")
        st.caption("Normalized 0–100% range comparing active case against benign cohort mean")
        norm_sample = [
            (user_inputs[f] - stats.loc["min", f]) / (stats.loc["max", f] - stats.loc["min", f])
            for f in features
        ]
        norm_benign = [
            (baselines.loc[1, f] - stats.loc["min", f]) / (stats.loc["max", f] - stats.loc["min", f])
            for f in features
        ]
        radar_labels = [f.replace("mean ", "").title() for f in features]
        st.pyplot(plot_morphology_radar(norm_sample, norm_benign, radar_labels), width="stretch")

        act1, act2 = st.columns(2)
        if act1.button("Log Case to Session", icon=":material/bookmark_add:", width="stretch"):
            st.session_state["case_history"].append(
                {
                    "Case ID": case_id,
                    "Classification": "High Risk" if prediction == 0 else "Low Risk",
                    "Malignant Prob": f"{malignant_prob:.1%}",
                    **{f.title(): round(user_inputs[f], 4) for f in features},
                }
            )
            st.toast(f"Logged {case_id} to session history.", icon=":material/check_circle:")

        report_txt = format_case_report(
            case_id, prediction, malignant_prob, benign_prob, user_inputs, features
        )
        act2.download_button(
            label="Export Report (.txt)",
            data=report_txt,
            file_name=f"{case_id.lower()}_triage_report.txt",
            mime="text/plain",
            icon=":material/download:",
            width="stretch",
        )

with tab_sim:
    s_left, s_right = st.columns([1.15, 1])

    with s_left:
        st.markdown("#### :material/ssid_chart: Single-Biomarker What-If Curve")
        st.caption("Observe how sweeping one parameter across its clinical range alters risk while holding others fixed")
        selected_feat = st.selectbox(
            "Select Biomarker to Sweep",
            options=features,
            format_func=lambda x: x.title(),
            icon=":material/tune:",
        )
        sweep_x, sweep_y = compute_sensitivity_sweep(
            pipeline=pipeline,
            base_inputs=user_inputs,
            features=features,
            target_feature=selected_feat,
            min_val=float(stats.loc["min", selected_feat]),
            max_val=float(stats.loc["max", selected_feat]),
        )
        sim_fig = plot_sensitivity_curve(
            sweep_values=sweep_x,
            malignant_probs=sweep_y,
            current_val=user_inputs[selected_feat],
            current_prob=malignant_prob,
            feature_label=selected_feat,
        )
        st.pyplot(sim_fig, width="stretch")

    with s_right:
        st.markdown("#### :material/bar_chart: Random Forest Feature Weights")
        st.caption("Relative Gini impurity reduction across 200 decision trees")
        st.pyplot(plot_feature_importance(importances), width="stretch")

with tab_batch:
    st.markdown("#### :material/folder_open: Multi-Sample CSV Screening")
    st.write("Upload a CSV file containing the 6 nuclear measurement columns for vectorized batch scoring.")

    template_df = pd.DataFrame(
        [
            baselines.loc[1].round(4).to_dict(),
            baselines.loc[0].round(4).to_dict(),
            stats.loc["mean"].round(4).to_dict(),
        ]
    )
    st.download_button(
        label="Download Sample CSV Template",
        data=template_df.to_csv(index=False),
        file_name="cellmorphix_batch_template.csv",
        mime="text/csv",
        icon=":material/table_view:",
    )

    uploaded = st.file_uploader("Upload Cytology Measurements (.csv)", type=["csv"])
    if uploaded is not None:
        batch_df = pd.read_csv(uploaded)
        missing = [c for c in features if c not in batch_df.columns]
        if missing:
            st.error(f"Missing required columns: {', '.join(missing)}")
        else:
            preds = pipeline.predict(batch_df[features])
            probs = pipeline.predict_proba(batch_df[features])[:, 0]
            scored = batch_df.copy()
            scored.insert(0, "Triage_Result", ["High Risk" if p == 0 else "Low Risk" for p in preds])
            scored.insert(1, "Malignant_Prob", [round(float(pr), 4) for pr in probs])

            st.success(f"Completed risk scoring for {len(scored)} samples.")
            st.dataframe(scored, width="stretch")
            st.download_button(
                label="Download Scored Results (.csv)",
                data=scored.to_csv(index=False),
                file_name="cellmorphix_scored_batch.csv",
                mime="text/csv",
                icon=":material/download:",
            )

with tab_history:
    st.markdown("#### :material/history: Session Case Comparison Log")
    if not st.session_state["case_history"]:
        st.info(
            "No cases logged in this session yet. Configure measurements in Diagnostic Assessment and click **Log Case to Session**.",
            icon=":material/info:",
        )
    else:
        hist_df = pd.DataFrame(st.session_state["case_history"])
        st.dataframe(hist_df, width="stretch", hide_index=True)
        h1, h2 = st.columns([1, 3])
        h1.download_button(
            label="Export Case Log (.csv)",
            data=hist_df.to_csv(index=False),
            file_name="cellmorphix_session_log.csv",
            mime="text/csv",
            icon=":material/download:",
            width="stretch",
        )
        if h2.button("Clear Session Log", icon=":material/delete:"):
            st.session_state["case_history"] = []
            st.rerun()
