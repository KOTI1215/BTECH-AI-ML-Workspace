"""
Advanced CareerMatch AI capabilities:
1. Interactive What-If Skill Score Simulator
2. Rule-Based STAR Bullet-Point Optimizer
3. Multi-Role Batch Job Description Ranker
"""

import re
import pandas as pd
from src.matcher import MatchResult, evaluate_resume_against_jd

WEAK_VERB_REPLACEMENTS: dict[str, str] = {
    "worked on": "Engineered and deployed",
    "helped with": "Collaborated to build and optimize",
    "responsible for": "Spearheaded and managed",
    "assisted in": "Contributed to designing and implementing",
    "assisted with": "Supported the development and testing of",
    "made": "Developed and architected",
    "used": "Leveraged",
    "did": "Executed",
    "handled": "Orchestrated and streamlined",
    "participated in": "Actively contributed to",
}


def simulate_score_boost(
    base_result: MatchResult,
    raw_resume: str,
    raw_jd: str,
    selected_missing_skills: list[str],
) -> dict[str, float]:
    """
    Recalculate exact ATS compatibility metrics if the candidate acquires
    and adds `selected_missing_skills` to their resume.
    """
    if not selected_missing_skills:
        return {
            "new_overall": base_result.overall_score,
            "new_skill_score": base_result.skill_score,
            "new_tfidf_score": base_result.tfidf_score,
            "delta": 0.0,
        }

    # Append simulated skills cleanly to a copy of the resume text and re-run real engine
    simulated_resume = f"{raw_resume}\nAdditional Skills: {', '.join(selected_missing_skills)}"
    updated_result = evaluate_resume_against_jd(simulated_resume, raw_jd)

    delta = round(updated_result.overall_score - base_result.overall_score, 1)
    return {
        "new_overall": updated_result.overall_score,
        "new_skill_score": updated_result.skill_score,
        "new_tfidf_score": updated_result.tfidf_score,
        "delta": delta,
    }


def analyze_and_rewrite_bullets(
    raw_resume: str, missing_skills: list[str], max_bullets: int = 5
) -> list[dict[str, str]]:
    """
    Identify resume experience/project lines that use passive phrasing or lack
    quantified impact, and produce actionable STAR-format upgrade templates.
    """
    lines = [line.strip() for line in raw_resume.splitlines() if len(line.strip()) > 18]
    rewrites: list[dict[str, str]] = []

    target_keywords = ", ".join(
        s.upper() if len(s) <= 3 else s.title() for s in missing_skills[:3]
    ) or "relevant domain tools"

    for line in lines:
        # Focus on bullet-like or action/project lines
        cleaned_line = re.sub(r"^[\-\•\*\d\.\)\s]+", "", line).strip()
        if len(cleaned_line) < 20:
            continue

        lower_line = cleaned_line.lower()
        matched_weak = next(
            (weak for weak in WEAK_VERB_REPLACEMENTS if weak in lower_line),
            None,
        )
        has_metric = bool(re.search(r"\b\d+(\.\d+)?%|\b\d+x\b|\b\d+\s*(ms|sec|hours|users|records|rows)\b", lower_line))

        if matched_weak or not has_metric:
            # Replace weak phrase if found; otherwise prepend a strong engineering verb
            if matched_weak:
                strong_verb = WEAK_VERB_REPLACEMENTS[matched_weak]
                improved_core = re.sub(
                    re.escape(matched_weak),
                    strong_verb,
                    cleaned_line,
                    count=1,
                    flags=re.IGNORECASE,
                )
                issue_tag = f"Passive phrasing ('{matched_weak}')"
            else:
                improved_core = f"Engineered and optimized {cleaned_line[0].lower() + cleaned_line[1:]}"
                issue_tag = "Missing quantified impact metric"

            if not has_metric:
                improved_core = improved_core.rstrip(".") + (
                    f", integrating [{target_keywords}] and improving [latency / accuracy / throughput] by [X%] on [N+ records]."
                )

            rewrites.append({
                "original": cleaned_line,
                "issue": issue_tag,
                "suggested": improved_core,
            })

        if len(rewrites) >= max_bullets:
            break

    return rewrites


def rank_multiple_roles(
    raw_resume: str, role_jds: dict[str, str]
) -> tuple[pd.DataFrame, dict[str, MatchResult]]:
    """
    Evaluate one resume against multiple target Job Descriptions and rank them
    from highest overall compatibility score to lowest.
    """
    rows: list[dict] = []
    detailed_results: dict[str, MatchResult] = {}

    for role_title, jd_text in role_jds.items():
        if not jd_text or len(jd_text.strip()) < 40:
            continue
        res = evaluate_resume_against_jd(raw_resume, jd_text)
        detailed_results[role_title] = res
        rows.append({
            "Target Role": role_title,
            "Overall Match (%)": res.overall_score,
            "Skill Match (%)": res.skill_score,
            "Context TF-IDF (%)": res.tfidf_score,
            "Matched Skills": len(res.matched_skills),
            "Missing Skills": len(res.missing_skills),
            "Top Gaps": ", ".join(res.missing_skills[:4]) if res.missing_skills else "None",
        })

    if not rows:
        return pd.DataFrame(), {}

    df = pd.DataFrame(rows).sort_values(by="Overall Match (%)", ascending=False).reset_index(drop=True)
    df.index = df.index + 1  # 1-based ranking
    df.index.name = "Rank"
    return df, detailed_results
