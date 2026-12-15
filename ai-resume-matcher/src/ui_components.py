"""
Reusable SaaS UI components, dark-mode Plotly visualizations,
and backend-derived resume strength extractors for CareerMatch AI.
"""

import html
import re
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from src.matcher import MatchResult
from src.skills_db import SKILL_TAXONOMY


def render_hero_banner() -> None:
    """Render the premium dark-navy & electric-gradient SaaS hero banner."""
    st.markdown(
        """
        <div class="hero-container">
            <div>
                <div class="hero-badges">
                    <span class="hero-badge">✦ AI-Powered</span>
                    <span class="hero-badge blue">◈ Resume Analysis</span>
                    <span class="hero-badge purple">⚡ ATS Optimization</span>
                </div>
                <h1 class="hero-title">AI Resume &amp; Job Description Matcher</h1>
                <p class="hero-subtitle">
                    Discover your career match. Analyze your resume. Improve your chances.
                </p>
            </div>
            <div style="flex-shrink: 0;">
                <svg width="132" height="112" viewBox="0 0 140 120" fill="none" xmlns="http://www.w3.org/2000/svg">
                    <defs>
                        <linearGradient id="aiGrad" x1="0" y1="0" x2="140" y2="120" gradientUnits="userSpaceOnUse">
                            <stop offset="0%" stop-color="#06B6D4"/>
                            <stop offset="50%" stop-color="#3B82F6"/>
                            <stop offset="100%" stop-color="#8B5CF6"/>
                        </linearGradient>
                    </defs>
                    <rect x="10" y="10" width="120" height="100" rx="18" fill="rgba(15,23,42,0.75)" stroke="url(#aiGrad)" stroke-width="2"/>
                    <circle cx="42" cy="42" r="8" fill="#06B6D4"/>
                    <circle cx="98" cy="38" r="8" fill="#8B5CF6"/>
                    <circle cx="70" cy="64" r="11" fill="url(#aiGrad)"/>
                    <circle cx="40" cy="86" r="7" fill="#3B82F6"/>
                    <circle cx="102" cy="84" r="7" fill="#06B6D4"/>
                    <line x1="42" y1="42" x2="70" y2="64" stroke="#38BDF8" stroke-width="1.8" stroke-opacity="0.75"/>
                    <line x1="98" y1="38" x2="70" y2="64" stroke="#A78BFA" stroke-width="1.8" stroke-opacity="0.75"/>
                    <line x1="40" y1="86" x2="70" y2="64" stroke="#60A5FA" stroke-width="1.8" stroke-opacity="0.75"/>
                    <line x1="102" y1="84" x2="70" y2="64" stroke="#38BDF8" stroke-width="1.8" stroke-opacity="0.75"/>
                </svg>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_skill_pills(skills: list[str], pill_class: str, empty_message: str) -> None:
    """Render XSS-safe glowing skill pills."""
    if not skills:
        st.caption(empty_message)
        return
    pills = "".join(
        f'<span class="{pill_class}">{html.escape(s.upper() if len(s) <= 3 else s.title())}</span>'
        for s in skills
    )
    st.markdown(f'<div class="badge-wrap">{pills}</div>', unsafe_allow_html=True)


def create_ats_gauge(score: float) -> go.Figure:
    """Build a dark glassmorphic circular ATS compatibility gauge chart."""
    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=score,
            number={"suffix": "%", "font": {"size": 46, "color": "#F8FAFC", "family": "Plus Jakarta Sans"}},
            title={"text": "ATS Compatibility Score", "font": {"size": 15, "color": "#94A3B8"}},
            gauge={
                "axis": {"range": [0, 100], "tickwidth": 1, "tickcolor": "#475569", "tickfont": {"color": "#94A3B8"}},
                "bar": {"color": "#06B6D4", "thickness": 0.28},
                "bgcolor": "rgba(15, 23, 42, 0.6)",
                "borderwidth": 1,
                "bordercolor": "rgba(148, 163, 184, 0.2)",
                "steps": [
                    {"range": [0, 50], "color": "rgba(244, 63, 94, 0.16)"},
                    {"range": [50, 75], "color": "rgba(59, 130, 246, 0.22)"},
                    {"range": [75, 100], "color": "rgba(6, 182, 212, 0.26)"},
                ],
                "threshold": {
                    "line": {"color": "#8B5CF6", "width": 3},
                    "thickness": 0.8,
                    "value": score,
                },
            },
        )
    )
    fig.update_layout(
        height=275,
        margin=dict(l=20, r=20, t=50, b=15),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font={"family": "Plus Jakarta Sans"},
    )
    return fig


def create_category_comparison_chart(result: MatchResult) -> go.Figure:
    """Compare required JD skills vs candidate resume skills across taxonomy domains."""
    categories = list(SKILL_TAXONOMY.keys())
    jd_counts = [len(result.jd_skills_by_cat.get(cat, [])) for cat in categories]
    matched_set = set(result.matched_skills)
    matched_counts = [
        len([s for s in result.jd_skills_by_cat.get(cat, []) if s in matched_set])
        for cat in categories
    ]
    short_labels = [c.replace(" & ", "/").replace(" Development", "") for c in categories]

    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            name="JD Required Skills",
            x=short_labels,
            y=jd_counts,
            marker_color="#8B5CF6",
            marker_line_width=0,
        )
    )
    fig.add_trace(
        go.Bar(
            name="Matched in Resume",
            x=short_labels,
            y=matched_counts,
            marker_color="#06B6D4",
            marker_line_width=0,
        )
    )
    fig.update_layout(
        barmode="group",
        title={"text": "Domain Skill Coverage Comparison", "font": {"size": 15, "color": "#F8FAFC"}},
        height=320,
        margin=dict(l=15, r=15, t=70, b=20),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(15, 23, 42, 0.45)",
        font={"color": "#CBD5E1", "family": "Plus Jakarta Sans"},
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "xanchor": "right", "x": 1},
        xaxis={"gridcolor": "rgba(148, 163, 184, 0.1)"},
        yaxis={"gridcolor": "rgba(148, 163, 184, 0.1)", "dtick": 1},
    )
    return fig


def create_keyword_bar_chart(keyword_df: pd.DataFrame) -> go.Figure:
    """Dark-theme horizontal bar chart of top JD keywords and match status."""
    df_sorted = keyword_df.sort_values("JD Importance", ascending=True)
    colors = ["#06B6D4" if status == "Matched" else "#F43F5E" for status in df_sorted["Status"]]

    fig = go.Figure(
        go.Bar(
            x=df_sorted["JD Importance"],
            y=df_sorted["Keyword / Phrase"],
            orientation="h",
            marker_color=colors,
            text=df_sorted["Status"],
            textposition="auto",
        )
    )
    fig.update_layout(
        title={"text": "Top Job Description Keywords (Cyan = Matched, Rose = Missing)", "font": {"size": 14, "color": "#F8FAFC"}},
        height=390,
        margin=dict(l=10, r=10, t=42, b=15),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(15, 23, 42, 0.45)",
        font={"color": "#CBD5E1", "family": "Plus Jakarta Sans"},
        xaxis={"title": "TF-IDF Weight in JD", "gridcolor": "rgba(148, 163, 184, 0.1)"},
        yaxis={"gridcolor": "rgba(148, 163, 184, 0.1)"},
    )
    return fig


def extract_resume_strengths(result: MatchResult, raw_resume: str) -> dict[str, list[str]]:
    """
    Derive genuine, non-fabricated resume strengths directly from MatchResult
    and extracted resume lines.
    """
    lines = [line.strip() for line in raw_resume.splitlines() if len(line.strip()) > 3]

    tech_strengths = [
        s.upper() if len(s) <= 3 else s.title()
        for s in result.matched_skills
    ]

    strong_keywords: list[str] = []
    if not result.keyword_df.empty:
        strong_keywords = result.keyword_df[result.keyword_df["Status"] == "Matched"]["Keyword / Phrase"].tolist()

    edu_pattern = re.compile(
        r"\b(b\.?tech|b\.?e|m\.?tech|bachelor|master|degree|university|institute|college|cgpa|gpa|cse|computer science|ai\s*&?\s*ml)\b",
        re.IGNORECASE,
    )
    education_lines = [line for line in lines if edu_pattern.search(line)][:3]

    exp_pattern = re.compile(
        r"\b(project|intern|internship|experience|built|developed|engineered|designed|deployed|implemented|improved|reduced|\d+%)\b",
        re.IGNORECASE,
    )
    experience_lines = [line for line in lines if exp_pattern.search(line)][:4]

    return {
        "technical_skills": tech_strengths,
        "strong_keywords": strong_keywords,
        "education": education_lines,
        "experience": experience_lines,
    }


def create_multi_role_chart(rank_df: pd.DataFrame) -> go.Figure:
    """Horizontal bar chart comparing resume compatibility across multiple target roles."""
    df_plot = rank_df.sort_values("Overall Match (%)", ascending=True)
    fig = go.Figure(
        go.Bar(
            x=df_plot["Overall Match (%)"],
            y=df_plot["Target Role"],
            orientation="h",
            marker=dict(
                color=df_plot["Overall Match (%)"],
                colorscale=[[0, "#8B5CF6"], [0.5, "#3B82F6"], [1, "#06B6D4"]],
            ),
            text=[f"{val}%" for val in df_plot["Overall Match (%)"]],
            textposition="auto",
        )
    )
    fig.update_layout(
        title={"text": "Role Compatibility Ranking", "font": {"size": 15, "color": "#F8FAFC"}},
        height=320,
        margin=dict(l=15, r=15, t=45, b=15),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(15, 23, 42, 0.45)",
        font={"color": "#CBD5E1", "family": "Plus Jakarta Sans"},
        xaxis={"range": [0, 105], "title": "Overall Match (%)", "gridcolor": "rgba(148, 163, 184, 0.1)"},
        yaxis={"gridcolor": "rgba(148, 163, 184, 0.1)"},
    )
    return fig
