"""
Core matching engine combining TF-IDF Cosine Similarity and Skill Taxonomy Coverage.
"""

from dataclasses import dataclass
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from src.text_processor import clean_text, extract_skills


@dataclass
class MatchResult:
    """Structured container for resume-JD evaluation results."""
    overall_score: float
    tfidf_score: float
    skill_score: float
    matched_skills: list[str]
    missing_skills: list[str]
    extra_resume_skills: list[str]
    resume_skills_by_cat: dict[str, list[str]]
    jd_skills_by_cat: dict[str, list[str]]
    keyword_df: pd.DataFrame
    recommendations: list[str]
    score_explanation: str


def _extract_top_keywords(
    clean_resume: str, clean_jd: str, top_n: int = 15
) -> pd.DataFrame:
    """
    Identify the top TF-IDF weighted terms in the Job Description and check
    their presence and frequency in the Resume.
    """
    vectorizer = TfidfVectorizer(ngram_range=(1, 2), max_features=500)
    tfidf_matrix = vectorizer.fit_transform([clean_jd, clean_resume])
    feature_names = vectorizer.get_feature_names_out()

    jd_weights = tfidf_matrix[0].toarray().flatten()
    resume_weights = tfidf_matrix[1].toarray().flatten()

    # Rank terms by importance in the Job Description
    top_indices = jd_weights.argsort()[::-1][:top_n]

    rows = []
    for idx in top_indices:
        if jd_weights[idx] <= 0:
            continue
        term = feature_names[idx]
        in_resume = resume_weights[idx] > 0
        rows.append({
            "Keyword / Phrase": term,
            "JD Importance": round(float(jd_weights[idx]), 3),
            "Resume TF-IDF": round(float(resume_weights[idx]), 3),
            "Status": "Matched" if in_resume else "Missing"
        })

    return pd.DataFrame(rows)


def _generate_recommendations(
    overall_score: float,
    tfidf_score: float,
    skill_score: float,
    missing_skills: list[str],
    keyword_df: pd.DataFrame,
    raw_resume: str
) -> list[str]:
    """Generate dynamic, data-driven improvement advice based on actual gaps."""
    tips: list[str] = []

    if missing_skills:
        top_missing = ", ".join(s.upper() if len(s) <= 3 else s.title() for s in missing_skills[:6])
        tips.append(
            f"**Add High-Priority Missing Skills:** Incorporate `{top_missing}` into your "
            "Technical Skills section and project bullet points—only if you have genuine hands-on familiarity."
        )

    if not keyword_df.empty:
        missing_kw = keyword_df[keyword_df["Status"] == "Missing"]["Keyword / Phrase"].tolist()[:5]
        if missing_kw:
            tips.append(
                f"**Mirror Job Description Terminology:** The JD emphasizes `{', '.join(missing_kw)}`. "
                "Weave these exact phrases naturally into your experience descriptions to pass ATS filters."
            )

    if tfidf_score < 45:
        tips.append(
            "**Align Role Context & Phrasing:** Your lexical similarity is below 45%. "
            "Tailor your professional summary and bullet verbs to reflect the specific domain responsibilities in the JD."
        )

    # Check for measurable impact metrics (numbers/percentages) in the resume
    has_metrics = any(char.isdigit() for char in raw_resume) and ("%" in raw_resume or "improved" in raw_resume.lower() or "reduced" in raw_resume.lower())
    if not has_metrics:
        tips.append(
            "**Quantify Your Achievements:** Add measurable outcomes (e.g., *'Improved model accuracy by 12%'* "
            "or *'Reduced API latency by 180ms'*) to strengthen recruiter impact."
        )

    if overall_score >= 75 and not missing_skills:
        tips.append(
            "**Strong Alignment:** Your profile aligns closely with the role. Focus on preparing concrete "
            "STAR-method stories around your top matched projects for interviews."
        )

    return tips


def evaluate_resume_against_jd(raw_resume: str, raw_jd: str) -> MatchResult:
    """
    Execute end-to-end NLP comparison between a resume and a job description.
    """
    clean_resume = clean_text(raw_resume)
    clean_jd = clean_text(raw_jd)

    # 1. Lexical Similarity via TF-IDF + Cosine Similarity
    vectorizer = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)
    tfidf_matrix = vectorizer.fit_transform([clean_resume, clean_jd])
    raw_cosine = float(cosine_similarity(tfidf_matrix[0:1], tfidf_matrix[1:2])[0][0])
    tfidf_score = round(min(raw_cosine * 100, 100.0), 1)

    # 2. Structured Skill Extraction & Overlap
    resume_skills_by_cat = extract_skills(raw_resume)
    jd_skills_by_cat = extract_skills(raw_jd)

    resume_skill_set = {s for skills in resume_skills_by_cat.values() for s in skills}
    jd_skill_set = {s for skills in jd_skills_by_cat.values() for s in skills}

    matched_skills = sorted(resume_skill_set.intersection(jd_skill_set))
    missing_skills = sorted(jd_skill_set.difference(resume_skill_set))
    extra_resume_skills = sorted(resume_skill_set.difference(jd_skill_set))

    if jd_skill_set:
        skill_score = round((len(matched_skills) / len(jd_skill_set)) * 100, 1)
    else:
        # Fallback if JD has no recognized taxonomy skills
        skill_score = tfidf_score

    # 3. Hybrid Weighted Composite Score (60% Hard Skills, 40% Contextual TF-IDF)
    overall_score = round((0.60 * skill_score) + (0.40 * tfidf_score), 1)

    # 4. Keyword Gap Table & Recommendations
    keyword_df = _extract_top_keywords(clean_resume, clean_jd, top_n=15)
    recommendations = _generate_recommendations(
        overall_score, tfidf_score, skill_score, missing_skills, keyword_df, raw_resume
    )

    if overall_score >= 75:
        tier = "Strong Match — High probability of passing automated ATS screening."
    elif overall_score >= 50:
        tier = "Moderate Match — Good core foundation, but targeted skill/keyword additions will boost ranking."
    else:
        tier = "Low Match — Significant skill or domain phrasing gaps detected relative to this role."

    score_explanation = (
        f"{tier} Computed via a hybrid model combining **Skill Coverage ({skill_score}%, weight 60%)** "
        f"and **TF-IDF Cosine Context Similarity ({tfidf_score}%, weight 40%)**."
    )

    return MatchResult(
        overall_score=overall_score,
        tfidf_score=tfidf_score,
        skill_score=skill_score,
        matched_skills=matched_skills,
        missing_skills=missing_skills,
        extra_resume_skills=extra_resume_skills,
        resume_skills_by_cat=resume_skills_by_cat,
        jd_skills_by_cat=jd_skills_by_cat,
        keyword_df=keyword_df,
        recommendations=recommendations,
        score_explanation=score_explanation
    )