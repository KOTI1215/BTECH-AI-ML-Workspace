"""
NLP text cleaning, normalization, lemmatization, and skill/keyword extraction.
"""

import re
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from src.skills_db import SKILL_TO_CATEGORY


def ensure_nltk_resources() -> None:
    """Download required NLTK corpora quietly if not already cached."""
    resources = [
        ("corpora/stopwords", "stopwords"),
        ("corpora/wordnet", "wordnet"),
        ("corpora/omw-1.4", "omw-1.4"),
    ]
    for path, package in resources:
        try:
            nltk.data.find(path)
        except LookupError:
            nltk.download(package, quiet=True)


ensure_nltk_resources()

_STOP_WORDS = set(stopwords.words("english"))
_LEMMATIZER = WordNetLemmatizer()


def clean_text(text: str) -> str:
    """
    Normalize text for TF-IDF vectorization while preserving tech symbols (+, #, .).
    """
    text = text.lower()
    text = re.sub(r"http\S+|www\.\S+|\S+@\S+", " ", text)
    text = re.sub(r"[^a-z0-9\+\#\./\s-]", " ", text)
    text = re.sub(r"(?<!\w)[\./-]+|[\./-]+(?!\w)", " ", text)

    tokens = text.split()
    cleaned_tokens = [
        _LEMMATIZER.lemmatize(tok)
        for tok in tokens
        if tok not in _STOP_WORDS and len(tok) > 1
    ]
    return " ".join(cleaned_tokens)


def extract_skills(raw_text: str) -> dict[str, list[str]]:
    """
    Identify skills from raw text using boundary-aware regex matching.
    """
    normalized = f" {raw_text.lower()} "
    categorized_matches: dict[str, list[str]] = {}

    for skill, category in SKILL_TO_CATEGORY.items():
        escaped = re.escape(skill)
        pattern = rf"(?<![a-z0-9\+\#]){escaped}(?![a-z0-9\+\#])"
        if re.search(pattern, normalized):
            categorized_matches.setdefault(category, []).append(skill)

    for category in categorized_matches:
        categorized_matches[category].sort()

    return categorized_matches
