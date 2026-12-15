import pandas as pd
import plotly.express as px
import streamlit as st
from src.database import load_customers, get_sql_cohort_summary
from src.ml_engine import train_churn_models, predict_customer_risk, FEATURE_COLS
from src.ui_effects import inject_wow_css, render_hero, render_kpi_card, build_risk_gauge

st.set_page_config(page_title="ChurnGuard AI | Retention Intelligence", page_icon="⚡", layout="wide")
inject_wow_css()
render_hero()

@st.cache_resource
def get_assets():
    df = load_customers()
    bundle = train_churn_models(df)
    return df, bundle

df, bundle = get_assets()
model = bundle["best_model"]

total_cust = len(df)
churn_rate = round(df["churn"].mean() * 100, 1)
rev_risk = df.loc[df["churn"] == 1, "monthly_charges"].sum()
best_auc = bundle["leaderboard"].iloc[0]["ROC-AUC"]

c1, c2, c3, c4 = st.columns(4)
with c1:
    render_kpi_card("Active Subscribers (SQL)", f"{total_cust:,}", "● Live SQLite Warehouse", "#34d399")
with c2:
    render_kpi_card("Portfolio Churn Rate", f"{churn_rate}%", "▲ Highest in Month-to-Month", "#f472b6")
with c3:
    render_kpi_card("Monthly Revenue at Risk", f"${rev_risk:,.0f}", "⚡ Recoverable via offers", "#fbbf24")
with c4:
    render_kpi_card(f"Champion ({bundle['best_model_name']})", f"{best_auc:.3f} AUC", "✓ Cross-validated pipeline", "#a78bfa")

st.markdown("<br>", unsafe_allow_html=True)
tab1, tab2, tab3, tab4 = st.tabs([
    "🎛️ 'What-If' Simulator & ROI",
    "📊 SQL Cohort & ML Telemetry",
    "📂 Batch Risk & Custom CSV",
    "🚀 Present & Future Updates"
])

with tab1:
    left, right = st.columns([1.05, 1.15], gap="large")
    with left:
        st.subheader("Customer Profile & Retention Levers")
        contract = st.selectbox("Contract Plan", ["Month-to-month", "One year", "Two year"])
        tenure = st.slider("Tenure (Months)", 1, 72, 6)
        monthly = st.slider("Monthly Charges ($)", 20.0, 125.0, 89.0, 1.0)
        tickets = st.slider("Support Tickets (Last 90 Days)", 0, 8, 3)
        tech_support = st.radio("Tech Support Add-On", ["No", "Yes"], horizontal=True)
        internet = st.selectbox("Internet Tier", ["Fiber optic", "DSL", "No"])
        payment = st.selectbox("Payment Method", ["Electronic check", "Credit card", "Bank transfer", "Mailed check"])

        st.markdown("---")
        discount_pct = st.slider("Retention Offer Discount (%)", 0, 30, 15, 5)
        effective_monthly = round(monthly * (1 - discount_pct / 100.0), 2)

        profile = {
            "tenure": tenure,
            "support_tickets": tickets,
            "monthly_charges": effective_monthly,
            "total_charges": round(effective_monthly * tenure, 2),
            "contract": contract,
            "internet_service": internet,
            "payment_method": payment,
            "tech_support": tech_support,
        }
        res = predict_customer_risk(model, profile)

    with right:
        badge_color = "#f43f5e" if res["risk_score"] >= 65 else ("#fbbf24" if res["risk_score"] >= 35 else "#10b981")
        st.markdown(f"<div style='text-align:center; font-weight:800; letter-spacing:0.12em; color:{badge_color};'>● {res['tier']}</div>", unsafe_allow_html=True)
        st.plotly_chart(build_risk_gauge(res["risk_score"]), use_container_width=True)

        retention_prob = max(0.0, 1.0 - res["probability"])
        expected_12m_saved = round(effective_monthly * 12 * retention_prob, 2)
        offer_cost_12m = round((monthly - effective_monthly) * 12, 2)
        r1, r2 = st.columns(2)
        with r1:
            render_kpi_card("12-Mo Expected Value Retained", f"${expected_12m_saved:,.0f}", f"At ${effective_monthly}/mo post-offer", "#34d399")
        with r2:
            render_kpi_card("12-Mo Incentive Cost", f"${offer_cost_12m:,.0f}", f"{discount_pct}% retention discount", "#f472b6")

        drivers_df = pd.DataFrame({
            "Factor": list(res["drivers"].keys()),
            "Impact": list(res["drivers"].values()),
        }).sort_values("Impact")
        fig_drv = px.bar(
            drivers_df, x="Impact", y="Factor", orientation="h",
            color="Impact", color_continuous_scale=["#10b981", "#a78bfa", "#f43f5e"],
            title="Explainable Churn Drivers (+ Increases Risk, - Protects Retention)",
        )
        fig_drv.update_layout(height=250, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", font_color="#f8fafc", coloraxis_showscale=False)
        st.plotly_chart(fig_drv, use_container_width=True)

with tab2:
    st.subheader("SQL Cohort Aggregation (`SELECT ... GROUP BY contract`)")
    cohort_df = get_sql_cohort_summary()
    st.dataframe(cohort_df, use_container_width=True, hide_index=True)

    col_a, col_b = st.columns(2)
    with col_a:
        fig_c = px.bar(cohort_df, x="Contract_Type", y="Churn_Rate_Pct", color="Contract_Type",
                       color_discrete_sequence=["#f43f5e", "#fbbf24", "#10b981"],
                       title="Churn Rate (%) by Contract Structure")
        fig_c.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", font_color="#f8fafc", showlegend=False)
        st.plotly_chart(fig_c, use_container_width=True)
    with col_b:
        fig_s = px.histogram(df, x="monthly_charges", color=df["churn"].map({0: "Retained", 1: "Churned"}),
                             barmode="overlay", nbins=30,
                             color_discrete_map={"Retained": "#34d399", "Churned": "#f472b6"},
                             title="Monthly Spend Distribution: Retained vs. Churned")
        fig_s.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", font_color="#f8fafc")
        st.plotly_chart(fig_s, use_container_width=True)

    st.subheader("Automated ML Model Benchmark Leaderboard")
    st.dataframe(bundle["leaderboard"], use_container_width=True, hide_index=True)

with tab3:
    st.subheader("Batch Customer Risk Scoring & CSV Export")
    uploaded_csv = st.file_uploader("Upload Custom Customer CSV (optional — defaults to live SQLite sample)", type=["csv"])
    if uploaded_csv is not None:
        batch_df = pd.read_csv(uploaded_csv)
    else:
        batch_df = df[["customer_id"] + FEATURE_COLS].head(30).copy()

    probs = model.predict_proba(batch_df[FEATURE_COLS])[:, 1]
    batch_df["Churn_Probability_Pct"] = (probs * 100).round(1)
    batch_df["Recommended_Action"] = batch_df["Churn_Probability_Pct"].apply(
        lambda p: "🔴 Immediate Call + 15% Loyalty Offer" if p >= 65 else ("🟡 Automated Tech-Support Upgrade" if p >= 35 else "🟢 Healthy — Standard Nurture")
    )
    batch_df = batch_df.sort_values("Churn_Probability_Pct", ascending=False)
    st.dataframe(batch_df, use_container_width=True, hide_index=True)
    st.download_button("⬇️ Download Prioritized Retention Playbook (CSV)", batch_df.to_csv(index=False), "churnguard_retention_playbook.csv", "text/csv")

with tab4:
    st.subheader("Product Architecture: Present Capabilities & Future Engineering Roadmap")
    u1, u2, u3 = st.columns(3, gap="medium")
    with u1:
        st.markdown("""
        <div class="road-card">
            <span class="road-tag" style="background:rgba(16,185,129,0.2); color:#34d399; border:1px solid #34d399;">● LIVE IN V1.2 (PRESENT)</span>
            <h4>Core SQL + ML Retention Engine</h4>
            <ul>
                <li><b>SQLite Cohort Warehouse:</b> Automated 2,500-subscriber database with SQL <code>GROUP BY</code> revenue-at-risk telemetry.</li>
                <li><b>Multi-Model Benchmark:</b> Trains & compares Logistic Regression, Random Forest, and Gradient Boosting pipelines.</li>
                <li><b>'What-If' Simulator + ROI:</b> Real-time risk gauge, factor impact chart, and 12-month retained value calculator.</li>
                <li><b>Batch CSV Scoring:</b> Upload custom subscriber CSVs and export prioritized outreach playbooks.</li>
            </ul>
        </div>
        """, unsafe_allow_html=True)
    with u2:
        st.markdown("""
        <div class="road-card">
            <span class="road-tag" style="background:rgba(244,114,182,0.2); color:#f472b6; border:1px solid #f472b6;">◐ NEXT SPRINT (V2.0)</span>
            <h4>True SHAP & Survival Modeling</h4>
            <ul>
                <li><b>TreeSHAP Local Explanations:</b> Exact Shapley additive force plots per subscriber instead of heuristic weights.</li>
                <li><b>Kaplan-Meier Survival Curves:</b> Predict <i>when</i> a customer will churn (30, 60, or 90 days) rather than binary risk alone.</li>
                <li><b>Cost-Sensitive Threshold Tuning:</b> Optimize decision thresholds directly against Customer Acquisition Cost (CAC) vs. LTV.</li>
                <li><b>Automated Drift Alerts:</b> PSI (Population Stability Index) monitoring on incoming batch CSV uploads.</li>
            </ul>
        </div>
        """, unsafe_allow_html=True)
    with u3:
        st.markdown("""
        <div class="road-card">
            <span class="road-tag" style="background:rgba(251,191,36,0.2); color:#fbbf24; border:1px solid #fbbf24;">◌ ENTERPRISE SCALE (V3.0)</span>
            <h4>Production API & CRM Webhooks</h4>
            <ul>
                <li><b>FastAPI Inference Microservice:</b> Sub-20ms REST scoring endpoint (<code>POST /v1/score</code>) with Pydantic validation.</li>
                <li><b>PostgreSQL / Cloud SQL Sync:</b> Live connection to production billing and Zendesk ticket tables.</li>
                <li><b>Automated Retention Triggers:</b> Webhook alerts to Slack/CRM when high-LTV accounts cross 70% churn risk.</li>
                <li><b>A/B Uplift Modeling:</b> Causal T-Learner to target only "persuadable" users and avoid wasting discounts.</li>
            </ul>
        </div>
        """, unsafe_allow_html=True)
