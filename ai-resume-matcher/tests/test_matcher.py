"""
Automated pytest suite for CareerMatch AI core NLP & advanced simulation engines.
"""

import pytest
from src.text_processor import extract_skills, clean_text
from src.matcher import evaluate_resume_against_jd
from src.advanced_features import (
    simulate_score_boost,
    analyze_and_rewrite_bullets,
    rank_multiple_roles,
)

SAMPLE_RESUME = """
B.Tech Computer Science and Engineering (AI & ML)
Skills: Python, Machine Learning, Pandas, NumPy, Scikit-learn, SQL, Git, Streamlit
Experience:
- Worked on a customer churn prediction model using Python and Scikit-learn.
- Responsible for cleaning datasets and building interactive dashboards in Streamlit.
"""

SAMPLE_JD = """
Role: Junior AI / ML Engineer
Requirements:
- Strong proficiency in Python, Machine Learning, Pandas, NumPy, Scikit-learn, and SQL.
- Experience deploying containerized services with Docker and AWS.
- Version control with Git and strong Communication skills.
"""


def test_special_token_skill_extraction():
    """Verify boundary-aware regex preserves special tech tokens like C++, C#, Node.js."""
    text = "Proficient in C++, C#, Node.js, CI/CD, and Python."
    extracted_by_cat = extract_skills(text)
    extracted = [skill for skills in extracted_by_cat.values() for skill in skills]
    assert "c++" in extracted
    assert "c#" in extracted
    assert "node.js" in extracted
    assert "ci/cd" in extracted
    assert "python" in extracted


def test_clean_text_removes_stopwords():
    """Verify lemmatization and stopword removal produce non-empty normalized tokens."""
    cleaned = clean_text("Developing scalable machine learning models in Python.")
    assert "python" in cleaned
    assert " in " not in f" {cleaned} "


def test_hybrid_matcher_scores_and_gaps():
    """Verify evaluate_resume_against_jd returns valid bounded scores and accurate skill sets."""
    result = evaluate_resume_against_jd(SAMPLE_RESUME, SAMPLE_JD)
    assert 0.0 <= result.overall_score <= 100.0
    assert 0.0 <= result.skill_score <= 100.0
    assert 0.0 <= result.tfidf_score <= 100.0
    assert "python" in result.matched_skills
    assert "scikit-learn" in result.matched_skills
    assert "docker" in result.missing_skills
    assert "aws" in result.missing_skills


def test_what_if_simulator_increases_score():
    """Verify adding missing JD skills raises the simulated ATS score."""
    base = evaluate_resume_against_jd(SAMPLE_RESUME, SAMPLE_JD)
    sim = simulate_score_boost(base, SAMPLE_RESUME, SAMPLE_JD, ["docker", "aws"])
    assert sim["new_overall"] > base.overall_score
    assert sim["delta"] > 0.0


def test_star_bullet_rewriter_detects_weak_verbs():
    """Verify passive phrases like 'Worked on' and 'Responsible for' trigger STAR upgrades."""
    rewrites = analyze_and_rewrite_bullets(SAMPLE_RESUME, ["docker", "aws"], max_bullets=3)
    assert len(rewrites) >= 2
    assert any("Passive phrasing" in item["issue"] for item in rewrites)


def test_multi_role_ranker_orders_highest_match_first():
    """Verify Multi-Role Ranker ranks the closest matching role at Rank 1."""
    roles = {
        "AI / ML Engineer": SAMPLE_JD,
        "Frontend React Developer": "Looking for React, TypeScript, CSS, HTML, Redux, Figma, GraphQL.",
    }
    rank_df, _ = rank_multiple_roles(SAMPLE_RESUME, roles)
    assert not rank_df.empty
    assert rank_df.iloc[0]["Target Role"] == "AI / ML Engineer"
    assert rank_df.iloc[0]["Overall Match (%)"] > rank_df.iloc[1]["Overall Match (%)"]

