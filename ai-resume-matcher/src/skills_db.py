"""
Curated taxonomy of technical, analytical, and professional skills
grouped by domain for structured extraction and gap analysis.
"""

SKILL_TAXONOMY: dict[str, list[str]] = {
    "Programming Languages": [
        "python", "java", "c", "c++", "c#", "javascript", "typescript",
        "sql", "r", "go", "rust", "scala", "bash", "shell", "php", "kotlin"
    ],
    "AI & Machine Learning": [
        "machine learning", "deep learning", "nlp", "natural language processing",
        "computer vision", "tensorflow", "pytorch", "keras", "scikit-learn",
        "xgboost", "lightgbm", "hugging face", "transformers", "llm",
        "generative ai", "rag", "langchain", "opencv", "feature engineering",
        "model deployment", "mlops", "reinforcement learning", "neural networks"
    ],
    "Data Science & Analytics": [
        "pandas", "numpy", "scipy", "matplotlib", "seaborn", "plotly",
        "tableau", "power bi", "excel", "statistics", "a/b testing",
        "data visualization", "data cleaning", "exploratory data analysis",
        "eda", "etl", "data warehousing", "spark", "pyspark", "hadoop"
    ],
    "Web & Backend Development": [
        "html", "css", "react", "angular", "vue", "node.js", "express",
        "django", "flask", "fastapi", "streamlit", "rest api", "graphql",
        "microservices", "asp.net", "spring boot"
    ],
    "Databases & Cloud": [
        "mysql", "postgresql", "mongodb", "sqlite", "redis", "oracle",
        "firebase", "aws", "azure", "gcp", "google cloud", "docker",
        "kubernetes", "ci/cd", "git", "github", "linux", "terraform"
    ],
    "Soft Skills & Methodologies": [
        "agile", "scrum", "problem solving", "communication", "leadership",
        "teamwork", "collaboration", "project management", "critical thinking",
        "stakeholder management", "time management", "mentoring"
    ]
}

SKILL_TO_CATEGORY: dict[str, str] = {
    skill: category
    for category, skills in SKILL_TAXONOMY.items()
    for skill in skills
}
