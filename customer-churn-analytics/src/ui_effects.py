import plotly.graph_objects as go
import streamlit as st

def inject_wow_css() -> None:
    st.markdown("""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;600;700;800&family=JetBrains+Mono:wght@600;700&display=swap');
    html, body, [class*="css"] { font-family: 'Plus Jakarta Sans', sans-serif; }
    .stApp {
        background-color: #0c0c0f;
        background-image:
            radial-gradient(circle at 15% 15%, rgba(245, 158, 11, 0.14), transparent 36%),
            radial-gradient(circle at 85% 20%, rgba(251, 113, 133, 0.14), transparent 38%),
            radial-gradient(circle at 50% 90%, rgba(45, 212, 191, 0.10), transparent 42%),
            linear-gradient(145deg, #0b0b0e 0%, #14141a 52%, #0e0d12 100%);
        color: #fafafa;
    }
    [data-testid="stSidebar"] { background: rgba(16, 16, 22, 0.85) !important; backdrop-filter: blur(22px); border-right: 1px solid rgba(245, 158, 11, 0.22); }
    .hero-shell {
        position: relative; padding: 1.8rem 2.1rem; border-radius: 24px; overflow: hidden; margin-bottom: 1.5rem;
        background: linear-gradient(135deg, rgba(24, 24, 32, 0.86), rgba(32, 26, 28, 0.72));
        backdrop-filter: blur(22px); border: 1px solid rgba(245, 158, 11, 0.35);
        box-shadow: 0 24px 60px rgba(0, 0, 0, 0.6), inset 0 1px 0 rgba(255, 255, 255, 0.14);
    }
    .hero-shell::after {
        content: ""; position: absolute; top: -50%; left: -60%; width: 45%; height: 200%;
        background: linear-gradient(90deg, transparent, rgba(251, 191, 36, 0.09), transparent);
        transform: rotate(24deg); animation: heroSweep 6.5s infinite ease-in-out; pointer-events: none;
    }
    @keyframes heroSweep { 0% { left: -60%; } 55%, 100% { left: 135%; } }
    .hero-badge {
        display: inline-flex; align-items: center; gap: 8px; padding: 5px 14px; border-radius: 999px;
        font-size: 0.75rem; font-weight: 700; letter-spacing: 0.08em; text-transform: uppercase;
        color: #fbbf24; background: rgba(245, 158, 11, 0.14); border: 1px solid rgba(251, 191, 36, 0.4); margin-bottom: 0.65rem;
    }
    .pulse-dot { width: 8px; height: 8px; border-radius: 50%; background: #f59e0b; box-shadow: 0 0 12px #f59e0b; animation: pulseGlow 1.7s infinite ease-in-out; }
    @keyframes pulseGlow { 0%, 100% { transform: scale(1); opacity: 1; } 50% { transform: scale(1.45); opacity: 0.5; } }
    .hero-title {
        font-size: 2.2rem; font-weight: 800; letter-spacing: -0.03em; margin: 0;
        background: linear-gradient(90deg, #ffffff 0%, #fbbf24 45%, #fb7185 82%, #2dd4bf 100%);
        -webkit-background-clip: text; -webkit-text-fill-color: transparent;
    }
    .hero-sub { color: #d4d4d8; font-size: 0.98rem; margin-top: 0.35rem; }
    .kpi-card {
        background: linear-gradient(160deg, rgba(26, 26, 34, 0.82), rgba(18, 18, 24, 0.62));
        backdrop-filter: blur(20px); border: 1px solid rgba(255, 255, 255, 0.12); border-radius: 20px;
        padding: 1.25rem 1.35rem; transition: transform 0.28s ease, border-color 0.28s ease, box-shadow 0.28s ease;
        box-shadow: 0 12px 34px rgba(0, 0, 0, 0.55);
    }
    .kpi-card:hover { transform: translateY(-6px) scale(1.018); border-color: rgba(251, 191, 36, 0.6); box-shadow: 0 18px 44px rgba(245, 158, 11, 0.2); }
    .kpi-label { font-size: 0.76rem; text-transform: uppercase; letter-spacing: 0.09em; color: #a1a1aa; font-weight: 700; }
    .kpi-val { font-family: 'JetBrains Mono', monospace; font-size: 1.9rem; font-weight: 700; color: #ffffff; margin: 0.32rem 0; }
    .kpi-delta { font-size: 0.82rem; font-weight: 600; }
    .road-card {
        background: linear-gradient(160deg, rgba(26, 26, 34, 0.84), rgba(18, 18, 24, 0.66));
        backdrop-filter: blur(18px); border: 1px solid rgba(251, 191, 36, 0.26); border-radius: 18px;
        padding: 1.35rem; height: 100%; transition: transform 0.25s ease, border-color 0.25s ease;
    }
    .road-card:hover { transform: translateY(-5px); border-color: rgba(251, 113, 133, 0.55); }
    .road-tag { display: inline-block; padding: 3px 10px; border-radius: 999px; font-size: 0.72rem; font-weight: 700; letter-spacing: 0.07em; margin-bottom: 0.6rem; }
    .stTabs [data-baseweb="tab-list"] { gap: 10px; background: rgba(22, 22, 29, 0.78); padding: 7px; border-radius: 16px; border: 1px solid rgba(255, 255, 255, 0.12); }
    .stTabs [data-baseweb="tab"] { border-radius: 11px; padding: 9px 18px; font-weight: 600; color: #d4d4d8; }
    .stTabs [aria-selected="true"] { background: linear-gradient(90deg, rgba(245, 158, 11, 0.26), rgba(251, 113, 133, 0.26)) !important; color: #ffffff !important; border: 1px solid rgba(251, 191, 36, 0.55) !important; }
    </style>
    """, unsafe_allow_html=True)

def render_hero() -> None:
    st.markdown("""
    <div class="hero-shell">
        <div class="hero-badge"><span class="pulse-dot"></span> SQL + ML Retention Intelligence v1.2</div>
        <h1 class="hero-title">ChurnGuard AI — Customer Retention Command Center</h1>
        <p class="hero-sub">Real-time SQLite cohort telemetry, multi-model churn scoring, ROI intervention simulator, and batch retention prioritization.</p>
    </div>
    """, unsafe_allow_html=True)

def render_kpi_card(label: str, value: str, delta: str, accent: str = "#fbbf24") -> None:
    st.markdown(f"""
    <div class="kpi-card" style="border-top: 3px solid {accent};">
        <div class="kpi-label">{label}</div>
        <div class="kpi-val" style="text-shadow: 0 0 22px {accent}44;">{value}</div>
        <div class="kpi-delta" style="color: {accent};">{delta}</div>
    </div>
    """, unsafe_allow_html=True)

def build_risk_gauge(score: float) -> go.Figure:
    color = "#fb7185" if score >= 65 else ("#fbbf24" if score >= 35 else "#2dd4bf")
    fig = go.Figure(go.Indicator(
        mode="gauge+number", value=score,
        number={"suffix": "%", "font": {"size": 46, "color": "#ffffff", "family": "JetBrains Mono"}},
        gauge={
            "axis": {"range": [0, 100], "tickcolor": "#a1a1aa"},
            "bar": {"color": color, "thickness": 0.3},
            "bgcolor": "rgba(24, 24, 32, 0.6)", "borderwidth": 1, "bordercolor": "rgba(255, 255, 255, 0.16)",
            "steps": [
                {"range": [0, 35], "color": "rgba(45, 212, 191, 0.16)"},
                {"range": [35, 65], "color": "rgba(251, 191, 36, 0.16)"},
                {"range": [65, 100], "color": "rgba(251, 113, 133, 0.20)"},
            ],
        },
    ))
    fig.update_layout(height=270, margin=dict(l=20, r=20, t=30, b=10), paper_bgcolor="rgba(0,0,0,0)", font={"color": "#fafafa"})
    return fig
