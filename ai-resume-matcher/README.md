# CareerMatch AI — AI Resume & Job Description Matcher

**Live Demo:** https://btech-ai-ml-workspace.onrender.com

An NLP-powered ATS compatibility, skill gap diagnostics, and career optimization platform built with Python, Scikit-learn, NLTK, Plotly, and Streamlit.

## Key Features
- **Privacy-First In-Memory PDF Parsing:** Extracts resume text strictly in RAM (io.BytesIO) without writing candidate PII to disk.
- **Hybrid Scoring Engine:** Combines structured domain skill coverage (60% weight) with sublinear bigram TF-IDF cosine similarity (40% weight).
- **Interactive What-If ATS Score Simulator:** Toggle missing skills to preview real-time ATS score improvements before editing your resume.
- **Smart STAR Bullet-Point Rewriter:** Flags passive phrasing and unquantified lines, generating action-verb-led STAR upgrade templates.
- **Multi-Role Batch Ranker:** Benchmarks one resume against multiple target job descriptions simultaneously to identify your best role fit.
- **Automated pytest Suite:** Unit tests covering special-token regex extraction, hybrid scoring, score simulation, bullet rewriting, and multi-role ranking.

## Tech Stack
- **Frontend & Visualization:** Streamlit, Custom Glassmorphic CSS, Plotly
- **NLP & Machine Learning:** Scikit-learn, NLTK, Pandas
- **Document Parsing & Testing:** pypdf, pytest

## Quick Start
1. git clone https://github.com/<your-username>/ai-resume-matcher.git
2. cd ai-resume-matcher
3. python -m venv venv && venv\Scripts\activate
4. pip install -r requirements.txt
5. python -m pytest -v
6. python -m streamlit run app.py
