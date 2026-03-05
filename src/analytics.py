"""Lightweight analytics utilities for ranked patent results."""

import re

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

GENERIC_TERMS = {
    "method",
    "methods",
    "system",
    "systems",
    "process",
    "processes",
    "apparatus",
    "device",
    "devices",
    "composition",
    "compositions",
    "use",
    "using",
    "treatment",
    "treating",
    "treated",
    "water",
    "waters",
    "wastewater",
    "agent",
    "agents",
    "material",
    "materials",
    "solution",
    "solutions",
}


def _is_useful_term(term: str) -> bool:
    cleaned = str(term).strip().lower()
    if len(cleaned) < 3:
        return False
    if cleaned in GENERIC_TERMS:
        return False

    words = re.findall(r"[a-z0-9]+", cleaned)
    if words and all(word in GENERIC_TERMS for word in words):
        return False

    return True


def extract_year(date_str: str) -> int | None:
    """Extract the first 4-digit year from a date-like string."""
    text = "" if date_str is None else str(date_str)
    match = re.search(r"\b(\d{4})\b", text)
    if not match:
        return None
    return int(match.group(1))


def year_trend(df: pd.DataFrame, date_col: str = "patent_date") -> pd.DataFrame:
    """Count ranked patents per year."""
    if date_col not in df.columns:
        return pd.DataFrame(columns=["year", "count"])

    years = df[date_col].apply(extract_year)
    trend = years.dropna().astype(int).value_counts().rename_axis("year").reset_index(name="count")
    if trend.empty:
        return pd.DataFrame(columns=["year", "count"])

    return trend.sort_values("year", ascending=True).reset_index(drop=True)


def top_terms(
    df: pd.DataFrame,
    text_col: str = "search_text",
    k: int = 15,
    max_docs: int = 200,
) -> pd.DataFrame:
    """Return top TF-IDF terms by average weight across top-ranked documents."""
    if text_col not in df.columns or k <= 0 or max_docs <= 0:
        return pd.DataFrame(columns=["term", "weight"])

    texts = df[text_col].head(int(max_docs)).fillna("").astype(str).str.strip()
    texts = texts[texts != ""]
    if texts.empty:
        return pd.DataFrame(columns=["term", "weight"])

    vectorizer = TfidfVectorizer(
        stop_words="english",
        ngram_range=(1, 2),
        max_features=5000,
    )

    try:
        matrix = vectorizer.fit_transform(texts.tolist())
    except ValueError:
        return pd.DataFrame(columns=["term", "weight"])

    terms = vectorizer.get_feature_names_out()
    weights = np.asarray(matrix.mean(axis=0)).ravel()

    result = pd.DataFrame({"term": terms, "weight": weights})
    result = result[result["term"].apply(_is_useful_term)]
    result = result.sort_values("weight", ascending=False).head(int(k)).reset_index(drop=True)
    return result


def score_stats(df: pd.DataFrame, score_col: str = "score") -> dict:
    """Return basic score statistics when a score column is available."""
    if score_col not in df.columns:
        return {}

    scores = pd.to_numeric(df[score_col], errors="coerce").dropna()
    if scores.empty:
        return {}

    return {
        "min": float(scores.min()),
        "mean": float(scores.mean()),
        "median": float(scores.median()),
        "max": float(scores.max()),
    }


if __name__ == "__main__":
    from src.api_patents import search_patents
    from src.explain import add_explanations
    from src.preprocess import prepare_patent_df
    from src.similarity import rank_patents_semantic

    df = search_patents("wastewater polymer", n=80)
    df = prepare_patent_df(df)
    ranked = rank_patents_semantic("wastewater polymer", df, top_k=20)
    ranked = add_explanations(ranked, "wastewater polymer")

    trend = year_trend(ranked)
    terms = top_terms(ranked)
    stats = score_stats(ranked)

    print(trend.tail(10).to_string(index=False))
    print(terms.head(10).to_string(index=False))
    print(top_terms(ranked).head(10).to_string(index=False))
    print(stats)
