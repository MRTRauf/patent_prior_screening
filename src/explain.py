"""Lightweight explainability helpers for ranked patent results."""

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


def _safe_text_series(df: pd.DataFrame, text_col: str) -> pd.Series:
    """Return a text series; build from title+abstract if needed."""
    if text_col in df.columns:
        return df[text_col].fillna("").astype(str)

    titles = df.get("patent_title", pd.Series("", index=df.index)).fillna("").astype(str)
    abstracts = (
        df.get("patent_abstract", pd.Series("", index=df.index)).fillna("").astype(str)
    )
    return (titles + " " + abstracts).str.strip()


def _top_terms_from_vector(
    row_vector,
    feature_names: np.ndarray,
    limit: int,
) -> list[str]:
    """Return top terms for a sparse TF-IDF row vector in score order."""
    if row_vector.nnz == 0 or limit <= 0:
        return []

    order = np.argsort(-row_vector.data)
    indices = row_vector.indices[order][:limit]
    return [str(feature_names[idx]) for idx in indices]


def _is_valid_term(term: str) -> bool:
    cleaned = term.strip().lower()
    if len(cleaned) < 3:
        return False
    if cleaned.replace(" ", "").isdigit():
        return False
    if cleaned in GENERIC_TERMS:
        return False
    return True


def _filter_terms(terms: list[str]) -> list[str]:
    return [term for term in terms if _is_valid_term(term)]


def add_explanations(
    df_ranked: pd.DataFrame,
    query_text: str,
    text_col: str = "search_text",
    top_m: int = 50,
    top_terms: int = 6,
) -> pd.DataFrame:
    """Add a simple term-based explanation column for ranked patent rows."""
    if not isinstance(df_ranked, pd.DataFrame):
        raise TypeError("df_ranked must be a pandas DataFrame")

    explained = df_ranked.copy()

    if explained.empty:
        explained["why_terms"] = pd.Series(dtype=str)
        return explained

    texts = _safe_text_series(explained, text_col)
    if text_col not in explained.columns:
        explained[text_col] = texts

    top_m = max(int(top_m), 0)
    top_terms = max(int(top_terms), 1)
    work_n = min(top_m, len(explained))

    why_terms = [""] * len(explained)
    if work_n == 0:
        explained["why_terms"] = why_terms
        return explained

    top_texts = texts.iloc[:work_n].tolist()
    query_text = (query_text or "").strip()

    vectorizer = TfidfVectorizer(
        stop_words="english",
        ngram_range=(1, 2),
        max_features=4000,
    )

    matrix = vectorizer.fit_transform([query_text] + top_texts)
    feature_names = vectorizer.get_feature_names_out()

    query_vector = matrix[0]
    patent_matrix = matrix[1:]

    query_terms = _filter_terms(
        _top_terms_from_vector(query_vector, feature_names, top_terms)
    )
    query_set = set(query_terms)

    for i in range(work_n):
        patent_terms = _filter_terms(
            _top_terms_from_vector(
                patent_matrix[i],
                feature_names,
                top_terms * 2,
            )
        )

        overlap = []
        for term in patent_terms:
            if term in query_set and term not in overlap:
                overlap.append(term)

        selected_terms = overlap[:top_terms]
        if len(selected_terms) < 2:
            for term in patent_terms:
                if term not in selected_terms:
                    selected_terms.append(term)
                if len(selected_terms) >= top_terms:
                    break

        why_terms[i] = ", ".join(selected_terms[:top_terms])

    explained["why_terms"] = why_terms
    return explained


if __name__ == "__main__":
    import pandas as pd

    from src.api_patents import search_patents
    from src.preprocess import prepare_patent_df
    from src.similarity import rank_patents_semantic

    pd.set_option("display.max_colwidth", None)
    pd.set_option("display.width", 220)

    df = search_patents("wastewater polymer", n=80)
    df = prepare_patent_df(df)
    ranked = rank_patents_semantic("wastewater polymer", df, top_k=20)
    ranked = add_explanations(ranked, "wastewater polymer")
    print(
        ranked[["patent_number", "patent_title", "score", "why_terms"]]
        .head(10)
        .to_string(index=False)
    )
