"""Semantic similarity ranking for patent records."""

import re
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd

if TYPE_CHECKING:
    from sentence_transformers import SentenceTransformer as SentenceTransformerType
else:
    SentenceTransformerType = Any

try:
    from sentence_transformers import SentenceTransformer
except ModuleNotFoundError:  # pragma: no cover - depends on environment setup
    SentenceTransformer = None


MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"


def expand_query(query_text: str) -> str:
    """Expand query text with simple domain-specific terms."""
    tokens = re.findall(r"[a-z0-9]+", query_text.lower())
    tokens = [token for token in tokens if len(token) >= 3]

    parts = [query_text, " ".join(tokens)]
    if "wastewater" in tokens:
        parts.append("wastewater treatment")
    if "polymer" in tokens:
        parts.append("polymer treatment")
    if len(tokens) <= 2:
        parts.append("industrial")

    return " ".join(part for part in parts if part).strip()


def _cosine_similarity(query_vec: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    """Compute cosine similarity between one vector and a matrix of vectors."""
    query_norm = np.linalg.norm(query_vec)
    matrix_norms = np.linalg.norm(matrix, axis=1)

    denom = matrix_norms * query_norm
    denom[denom == 0] = 1.0

    return (matrix @ query_vec) / denom


def _embed_with_cache(
    model: SentenceTransformerType, texts: list[str]
) -> dict[str, np.ndarray]:
    """Encode unique texts once and return an in-memory embedding cache."""
    unique_texts = list(dict.fromkeys(texts))
    unique_embeddings = model.encode(unique_texts, convert_to_numpy=True)
    return {text: emb for text, emb in zip(unique_texts, unique_embeddings)}


def rank_patents_semantic(
    query_text: str,
    df: pd.DataFrame,
    top_k: int | None = None,
    text_col: str = "search_text",
) -> pd.DataFrame:
    """Rank patents by semantic similarity to a query string."""
    if not isinstance(df, pd.DataFrame):
        raise TypeError("df must be a pandas DataFrame")

    if not query_text or not query_text.strip():
        raise ValueError("query_text must be a non-empty string")

    ranked = df.copy()

    title_text = ranked.get("patent_title", pd.Series("", index=ranked.index))
    abstract_text = ranked.get("patent_abstract", pd.Series("", index=ranked.index))
    ranked["title_text"] = title_text.fillna("").astype(str)
    ranked["full_text"] = (ranked["title_text"] + " " + abstract_text.fillna("").astype(str)).str.strip()

    if text_col not in ranked.columns:
        ranked[text_col] = ranked["full_text"]
    else:
        ranked[text_col] = ranked[text_col].fillna("").astype(str)

    if ranked.empty:
        ranked["score_title"] = pd.Series(dtype=float)
        ranked["score_full"] = pd.Series(dtype=float)
        ranked["score"] = pd.Series(dtype=float)
        if top_k is not None:
            return ranked.head(max(int(top_k), 0))
        return ranked

    if SentenceTransformer is None:
        raise RuntimeError(
            "sentence-transformers is required. Install it with: "
            "pip install sentence-transformers"
        )

    model = SentenceTransformer(MODEL_NAME)

    expanded_query = expand_query(query_text.strip())
    title_texts = ranked["title_text"].tolist()
    full_texts = ranked["full_text"].tolist()

    embedding_cache = _embed_with_cache(
        model,
        [expanded_query] + title_texts + full_texts,
    )
    query_embedding = embedding_cache[expanded_query]
    title_embeddings = np.vstack([embedding_cache[text] for text in title_texts])
    full_embeddings = np.vstack([embedding_cache[text] for text in full_texts])

    score_title = _cosine_similarity(query_embedding, title_embeddings).astype(float)
    score_full = _cosine_similarity(query_embedding, full_embeddings).astype(float)
    score = 0.6 * score_title + 0.4 * score_full

    ranked["score_title"] = score_title
    ranked["score_full"] = score_full
    ranked["score"] = score.astype(float)

    ranked = ranked.sort_values("score", ascending=False).reset_index(drop=True)

    if top_k is not None:
        top_k = int(top_k)
        if top_k <= 0:
            return ranked.head(0)
        return ranked.head(top_k).reset_index(drop=True)

    return ranked


if __name__ == "__main__":
    from src.api_patents import search_patents

    df = search_patents("wastewater polymer", n=50)
    ranked = rank_patents_semantic("wastewater polymer", df, top_k=10)
    print(
        ranked[
            ["patent_number", "patent_title", "score", "score_title", "score_full"]
        ]
        .head(10)
        .to_string(index=False)
    )
