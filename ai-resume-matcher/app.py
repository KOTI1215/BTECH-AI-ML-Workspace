"""
CareerMatch AI — AI Resume & Job Description Matcher
Main Streamlit SaaS Application Controller.
"""

from pathlib import Path
import html
import streamlit as st

from src.pdf_parser import extract_text_from_pdf, PDFExtractionError
from src.matcher import evaluate_resume_against_jd, MatchResult
from src.report_generator import build_markdown_report
from src.ui_components import (
    render_hero_banner,
    render_skill_pills,
    create_ats_gauge,
    create_category_comparison_chart,
    create_keyword_bar_chart,
    extract_resume_strengths,
)

# Page Configuration
st.set_page_config(
    page_title="CareerMatch AI | Resume & JD Matcher",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded",
)

EXAMPLE_JD = """Role: Junior AI / Machine Learning Engineer
Location: Bengaluru / Hyderabad (Hybrid)

Responsibilities:
- Design, train, and evaluate machine learning and natural language processing models using Python and Scikit-learn.
- Build end-to-end data preprocessing pipelines with Pandas and NumPy.
- Develop interactive analytical web dashboards using Streamlit or FastAPI.
- Query structured datasets using SQL and collaborate with engineering teams via Git and GitHub.
- Deploy containerized ML services using Docker and AWS.

Required Skills:
Python, Machine Learning, NLP, Scikit-learn, Pandas, NumPy, SQL, Streamlit, Git, Docker, AWS, Problem Solving, Communication."""


def load_css(css_path: str) -> None:
    """Inject custom dark-navy glassmorphic SaaS styling."""
    path = Path(css_path)
    if path.exists():
        st.markdown(f"<style>{path.read_text(encoding='utf-8')}</style>", unsafe_allow_html=True)


def render_sidebar() -> str:
    """Render the CareerMatch AI navigation sidebar and footer."""
    with st.sidebar:
        st.markdown(
            """
            <div class="sidebar-brand">
                <div class="brand-logo-box">CM</div>
                <div>
                    <div class="brand-title">CareerMatch AI</div>
                    <div class="brand-sub">Intelligent ATS &amp; Skill Engine</div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        nav_choice = st.radio(
            "Navigation",
            options=[
                "Dashboard",
                "Resume Analyzer",
                "Job Description Matcher",
                "Skills Gap Analysis",
                "Resume Improvement",
                "About Project",
                "Technology Stack",
            ],
            label_visibility="collapsed",
        )

        st.markdown("---")
        st.caption("🔒 **In-Memory Privacy:** Uploaded resumes are processed strictly in RAM (`io.BytesIO`) and never stored on disk.")

        st.markdown(
            """
            <div class="sidebar-footer">
                Powered by AI | Built for Career Growth
            </div>
            """,
            unsafe_allow_html=True,
        )
    return nav_choice


def render_input_workspace(focus_mode: str = "both") -> None:
    """Render the two glassmorphic Upload & Target Job Description cards."""
    if "jd_input" not in st.session_state:
        st.session_state["jd_input"] = ""

    col_left, col_right = st.columns([1, 1.15], gap="large")

    with col_left:
        st.markdown(
            """
            <div class="glass-card">
                <div class="card-header-title">📄 Upload Your Resume</div>
                <div class="card-header-sub">
                    Drag &amp; drop your resume below • Supported: <b>PDF</b> • Max size: <b>5 MB</b>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        uploaded_file = st.file_uploader(
            "Upload PDF Resume",
            type=["pdf"],
            label_visibility="collapsed",
            help="Text-based PDF resumes only. Scanned image-only PDFs cannot be parsed.",
        )
        if uploaded_file is not None:
            st.session_state["uploaded_pdf"] = uploaded_file
            size_kb = uploaded_file.size / 1024
            st.success(f"Uploaded: **{uploaded_file.name}** ({size_kb:.1f} KB)")
        elif "uploaded_pdf" in st.session_state:
            prev = st.session_state["uploaded_pdf"]
            st.info(f"Active Resume in Session: **{prev.name}** ({prev.size / 1024:.1f} KB)")

    with col_right:
        st.markdown(
            """
            <div class="glass-card">
                <div class="card-header-title">🎯 Target Job Description</div>
                <div class="card-header-sub">
                    Paste the complete job posting including required skills and responsibilities
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        btn_c1, btn_c2, _ = st.columns([2.1, 1.0, 1.1])
        with btn_c1:
            if st.button("Load Example JD", key="load_example_btn"):
                st.session_state["jd_input"] = EXAMPLE_JD
                st.rerun()
        with btn_c2:
            if st.button("Clear", key="clear_jd_btn"):
                st.session_state["jd_input"] = ""
                st.session_state.pop("match_result", None)
                st.rerun()

        jd_text = st.text_area(
            "Job Description Input",
            key="jd_input",
            height=175,
            label_visibility="collapsed",
            placeholder="Paste target job description here (e.g., responsibilities, required Python/ML/SQL skills, tools, qualifications)...",
        )

    st.markdown("<div style='height: 0.4rem;'></div>", unsafe_allow_html=True)
    analyze_clicked = st.button("🚀 Analyze My Resume", type="primary", use_container_width=True)

    if analyze_clicked:
        active_file = uploaded_file or st.session_state.get("uploaded_pdf")
        if active_file is None:
            st.warning("Please upload a PDF resume in the left card before analyzing.")
            return
        if not jd_text or len(jd_text.strip()) < 50:
            st.warning("Please paste a complete job description (at least 50 characters) or click 'Load Example JD'.")
            return

        with st.spinner("Running NLP tokenization, TF-IDF vectorization, and skill taxonomy analysis..."):
            try:
                resume_text = extract_text_from_pdf(active_file)
                result: MatchResult = evaluate_resume_against_jd(resume_text, jd_text)
                st.session_state["match_result"] = result
                st.session_state["resume_filename"] = active_file.name
                st.session_state["extracted_preview"] = resume_text
            except PDFExtractionError as err:
                st.error(f"PDF Validation Error: {err}")
            except Exception as exc:
                st.error(f"Unexpected analysis error: {exc}")


def render_results_dashboard(result: MatchResult, resume_text: str, filename: str) -> None:
    """Render the full 5-part real-data results dashboard."""
    st.markdown("---")
    st.markdown("### 📊 AI Compatibility & Diagnostic Results")

    # A. ATS Compatibility Score + Core KPIs
    g_col, kpi_col = st.columns([1.05, 1.35], gap="large")
    with g_col:
        st.markdown('<div class="glass-card">', unsafe_allow_html=True)
        st.plotly_chart(create_ats_gauge(result.overall_score), use_container_width=True)
        st.markdown("</div>", unsafe_allow_html=True)

    with kpi_col:
        k1, k2, k3 = st.columns(3)
        with k1:
            st.markdown(
                f"""
                <div class="kpi-card">
                    <div class="kpi-label">Skill Match</div>
                    <div class="kpi-value">{result.skill_score}%</div>
                    <div class="kpi-delta">60% Score Weight</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with k2:
            st.markdown(
                f"""
                <div class="kpi-card">
                    <div class="kpi-label">Context TF-IDF</div>
                    <div class="kpi-value">{result.tfidf_score}%</div>
                    <div class="kpi-delta">40% Score Weight</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with k3:
            st.markdown(
                f"""
                <div class="kpi-card">
                    <div class="kpi-label">Skill Gaps</div>
                    <div class="kpi-value">{len(result.missing_skills)}</div>
                    <div class="kpi-delta">{len(result.matched_skills)} Matched</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        st.markdown("<div style='height: 0.75rem;'></div>", unsafe_allow_html=True)
        st.info(result.score_explanation)

        report_md = build_markdown_report(result, filename)
        st.download_button(
            label="📥 Download Full Evaluation Report (.md)",
            data=report_md,
            file_name="careermatch_ai_report.md",
            mime="text/markdown",
            use_container_width=True,
        )

    # B. Skills Analysis & E. Visual Analytics
    st.markdown("#### 🧠 Skills Analysis & Domain Coverage")
    s1, s2 = st.columns([1.15, 1], gap="large")

    with s1:
        st.markdown('<div class="glass-card">', unsafe_allow_html=True)
        st.markdown(f"**✅ Matched Skills ({len(result.matched_skills)})**")
        render_skill_pills(result.matched_skills, "pill-matched", "No overlapping skills detected yet.")

        st.markdown(f"**⚠️ Missing Required Skills ({len(result.missing_skills)})**")
        render_skill_pills(result.missing_skills, "pill-missing", "Zero missing skills — full taxonomy match!")

        st.markdown(f"**✨ Additional / Recommended Transferable Skills ({len(result.extra_resume_skills)})**")
        render_skill_pills(
            result.extra_resume_skills,
            "pill-recommended",
            "No additional taxonomy skills outside the JD.",
        )
        st.markdown("</div>", unsafe_allow_html=True)

    with s2:
        st.markdown('<div class="glass-card">', unsafe_allow_html=True)
        st.plotly_chart(create_category_comparison_chart(result), use_container_width=True)
        st.markdown("</div>", unsafe_allow_html=True)

    # C. Resume Strengths (100% Extracted from Backend)
    strengths = extract_resume_strengths(result, resume_text)
    st.markdown("#### 🛡️ Resume Strengths (Extracted from Candidate Profile)")
    st_c1, st_c2 = st.columns(2, gap="large")

    with st_c1:
        st.markdown('<div class="glass-card">', unsafe_allow_html=True)
        st.markdown("**💻 Technical Skills Alignment**")
        if strengths["technical_skills"]:
            st.write(", ".join(strengths["technical_skills"]))
        else:
            st.caption("No overlapping technical skills detected against this JD.")

        st.markdown("**🔑 Strong Matched Keywords**")
        if strengths["strong_keywords"]:
            st.write(", ".join(strengths["strong_keywords"][:10]))
        else:
            st.caption("No high-weight JD keywords matched in resume text.")
        st.markdown("</div>", unsafe_allow_html=True)

    with st_c2:
        st.markdown('<div class="glass-card">', unsafe_allow_html=True)
        st.markdown("**🎓 Education Relevance**")
        if strengths["education"]:
            for line in strengths["education"]:
                st.markdown(f"- {html.escape(line)}")
        else:
            st.caption("No explicit degree or university lines detected in extracted text.")

        st.markdown("**💼 Relevant Experience & Projects**")
        if strengths["experience"]:
            for line in strengths["experience"]:
                st.markdown(f"- {html.escape(line)}")
        else:
            st.caption("No project or quantified experience bullets detected in extracted text.")
        st.markdown("</div>", unsafe_allow_html=True)

    # D. Improvement Suggestions & Keyword Diagnostics
    st.markdown("#### 🎯 Improvement Suggestions & Keyword Diagnostics")
    imp_c1, imp_c2 = st.columns([1.15, 1], gap="large")

    with imp_c1:
        st.markdown('<div class="glass-card">', unsafe_allow_html=True)
        if not result.keyword_df.empty:
            st.plotly_chart(create_keyword_bar_chart(result.keyword_df), use_container_width=True)
        else:
            st.caption("Insufficient keyword density to display keyword chart.")
        st.markdown("</div>", unsafe_allow_html=True)

    with imp_c2:
        st.markdown('<div class="glass-card">', unsafe_allow_html=True)
        st.markdown("**📌 Job-Specific Optimization Plan**")
        for idx, tip in enumerate(result.recommendations, start=1):
            st.markdown(f"{idx}. {tip}")
        st.markdown("</div>", unsafe_allow_html=True)


def render_about_view() -> None:
    """Render the About Project architecture & methodology view."""
    st.markdown(
        """
        <div class="glass-card">
            <div class="card-header-title">ℹ️ About CareerMatch AI</div>
            <div class="card-header-sub">Transparent, deterministic NLP resume-to-job matching engine</div>
            <p style="color:#CBD5E1; line-height:1.65;">
                <b>CareerMatch AI</b> bridges the gap between candidate resumes and modern Applicant Tracking Systems (ATS).
                Rather than relying on black-box generative guesses, it executes a deterministic two-stage NLP pipeline:
            </p>
            <ul style="color:#CBD5E1; line-height:1.7;">
                <li><b>Stage 1 — Structured Skill Taxonomy (60% Weight):</b> Boundary-aware regex extraction across Programming, AI/ML, Data Science, Web/Backend, Cloud/DevOps, and Soft Skills (preserving tokens like <code>C++</code>, <code>C#</code>, <code>Node.js</code>, and <code>CI/CD</code>).</li>
                <li><b>Stage 2 — Sublinear N-Gram TF-IDF Cosine Similarity (40% Weight):</b> Captures unigram and bigram contextual phrasing alignment while preventing keyword-stuffing inflation.</li>
                <li><b>Zero-Retention Privacy:</b> PDF files are decoded strictly in volatile memory via <code>io.BytesIO</code>.</li>
            </ul>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_tech_stack_view() -> None:
    """Render the Technology Stack breakdown view."""
    c1, c2, c3 = st.columns(3, gap="medium")
    with c1:
        st.markdown(
            """
            <div class="glass-card">
                <div class="card-header-title">🧠 NLP &amp; Machine Learning</div>
                <ul style="color:#CBD5E1; line-height:1.8;">
                    <li><b>Scikit-learn:</b> TfidfVectorizer &amp; Cosine Similarity</li>
                    <li><b>NLTK:</b> WordNet Lemmatization &amp; Stopwords</li>
                    <li><b>Pandas:</b> Keyword weight ranking &amp; diagnostics</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c2:
        st.markdown(
            """
            <div class="glass-card">
                <div class="card-header-title">📄 Document Ingestion</div>
                <ul style="color:#CBD5E1; line-height:1.8;">
                    <li><b>pypdf:</b> Fast in-memory PDF text extraction</li>
                    <li><b>io.BytesIO:</b> Zero-disk-write PII protection</li>
                    <li><b>Custom Validators:</b> Encryption &amp; scan detection</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c3:
        st.markdown(
            """
            <div class="glass-card">
                <div class="card-header-title">🎨 SaaS Frontend &amp; Charts</div>
                <ul style="color:#CBD5E1; line-height:1.8;">
                    <li><b>Streamlit:</b> Reactive Python web application</li>
                    <li><b>Plotly:</b> Interactive ATS gauges &amp; bar charts</li>
                    <li><b>Custom CSS:</b> Glassmorphism &amp; gradient UI</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )


def main() -> None:
    load_css("assets/style.css")
    active_page = render_sidebar()
    render_hero_banner()

    if active_page == "About Project":
        render_about_view()
        return

    if active_page == "Technology Stack":
        render_tech_stack_view()
        return

    # Workspace views: Dashboard, Resume Analyzer, Job Description Matcher, Skills Gap, Resume Improvement
    render_input_workspace(focus_mode=active_page)

    if "match_result" in st.session_state:
        result: MatchResult = st.session_state["match_result"]
        resume_text: str = st.session_state.get("extracted_preview", "")
        filename: str = st.session_state.get("resume_filename", "resume.pdf")

        if active_page == "Skills Gap Analysis":
            st.markdown("---")
            st.markdown("### 🧠 Focused Skills Gap Analysis")
            c1, c2 = st.columns([1.15, 1], gap="large")
            with c1:
                st.markdown('<div class="glass-card">', unsafe_allow_html=True)
                st.markdown(f"**✅ Matched Skills ({len(result.matched_skills)})**")
                render_skill_pills(result.matched_skills, "pill-matched", "None detected.")
                st.markdown(f"**⚠️ Missing Required Skills ({len(result.missing_skills)})**")
                render_skill_pills(result.missing_skills, "pill-missing", "None missing!")
                st.markdown(f"**✨ Additional Resume Skills ({len(result.extra_resume_skills)})**")
                render_skill_pills(result.extra_resume_skills, "pill-recommended", "None.")
                st.markdown("</div>", unsafe_allow_html=True)
            with c2:
                st.markdown('<div class="glass-card">', unsafe_allow_html=True)
                st.plotly_chart(create_category_comparison_chart(result), use_container_width=True)
                st.markdown("</div>", unsafe_allow_html=True)

        elif active_page == "Resume Improvement":
            st.markdown("---")
            st.markdown("### 🎯 Focused Resume Improvement Plan")
            st.markdown('<div class="glass-card">', unsafe_allow_html=True)
            for idx, tip in enumerate(result.recommendations, start=1):
                st.markdown(f"{idx}. {tip}")
            st.markdown("</div>", unsafe_allow_html=True)
            if not result.keyword_df.empty:
                st.dataframe(result.keyword_df, use_container_width=True, hide_index=True)

        else:
            render_results_dashboard(result, resume_text, filename)
    else:
        st.markdown(
            """
            <div class="glass-card" style="text-align:center; padding: 2rem;">
                <div style="font-size:1.1rem; font-weight:700; color:#F8FAFC; margin-bottom:0.35rem;">
                    Ready to Evaluate Your Resume
                </div>
                <div style="color:#94A3B8; font-size:0.9rem;">
                    Upload a PDF resume on the left, paste a target job description (or click <b>Load Example JD</b>) on the right, and click <b>Analyze My Resume</b>.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )


if __name__ == "__main__":
    main()


