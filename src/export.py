"""Export helpers for ranked patent screening runs."""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

import pandas as pd


def _score_stats(df: pd.DataFrame) -> dict:
    if "score" not in df.columns:
        return {}

    scores = pd.to_numeric(df["score"], errors="coerce").dropna()
    if scores.empty:
        return {}

    return {
        "min": float(scores.min()),
        "mean": float(scores.mean()),
        "median": float(scores.median()),
        "max": float(scores.max()),
    }


def _top_companies(df: pd.DataFrame) -> list[dict]:
    if "company" not in df.columns:
        return []

    company_series = df["company"].fillna("").astype(str).str.strip()
    company_series = company_series[
        (company_series != "") & (company_series.str.lower() != "unknown")
    ]
    if company_series.empty:
        return []

    counts = company_series.value_counts().reset_index()
    counts.columns = ["company", "count"]
    return counts.to_dict(orient="records")


def export_run(
    query: str,
    ranked_df: pd.DataFrame,
    trend_df: pd.DataFrame | None = None,
    terms_df: pd.DataFrame | None = None,
    out_root: str = "outputs/exports",
    top_k: int = 50,
) -> dict:
    """Export ranked results, summary metadata, and an append-only run log."""
    if not isinstance(ranked_df, pd.DataFrame):
        raise TypeError("ranked_df must be a pandas DataFrame")

    now = datetime.now()
    run_id = now.strftime("%Y%m%d_%H%M%S")

    root = Path(out_root)
    folder = root / run_id
    folder.mkdir(parents=True, exist_ok=True)

    top_k = int(top_k)
    if top_k < 0:
        top_k = 0

    ranked_top = ranked_df.head(top_k)
    csv_path = folder / "ranked_patents.csv"
    ranked_top.to_csv(csv_path, index=False)

    summary = {
        "run_id": run_id,
        "query": query,
        "generated_at": now.isoformat(),
        "n_ranked": int(len(ranked_df)),
        "top_k": int(top_k),
        "score_stats": _score_stats(ranked_df),
        "year_trend": [],
        "top_terms": [],
        "top_companies": _top_companies(ranked_top),
    }

    if trend_df is not None and isinstance(trend_df, pd.DataFrame) and not trend_df.empty:
        cols = [c for c in ["year", "count"] if c in trend_df.columns]
        if cols:
            summary["year_trend"] = trend_df[cols].to_dict(orient="records")

    if terms_df is not None and isinstance(terms_df, pd.DataFrame) and not terms_df.empty:
        cols = [c for c in ["term", "weight"] if c in terms_df.columns]
        if cols:
            terms_records = terms_df[cols].copy()
            if "weight" in terms_records.columns:
                terms_records["weight"] = pd.to_numeric(
                    terms_records["weight"], errors="coerce"
                )
            summary["top_terms"] = terms_records.to_dict(orient="records")

    json_path = folder / "summary.json"
    json_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    log_path = root / "run_log.csv"
    log_row = pd.DataFrame(
        [
            {
                "timestamp": now.isoformat(),
                "run_id": run_id,
                "query": query,
                "n_ranked": int(len(ranked_df)),
                "top_k": int(top_k),
                "csv_path": str(csv_path),
                "json_path": str(json_path),
            }
        ]
    )
    log_row.to_csv(log_path, mode="a", header=not log_path.exists(), index=False)

    return {
        "run_id": run_id,
        "folder": str(folder),
        "csv_path": str(csv_path),
        "json_path": str(json_path),
        "log_path": str(log_path),
    }


if __name__ == "__main__":
    from src.analytics import top_terms, year_trend
    from src.api_patents import search_patents
    from src.explain import add_explanations
    from src.preprocess import prepare_patent_df
    from src.similarity import rank_patents_semantic

    query = "wastewater polymer"
    df = search_patents(query, n=80)
    df = prepare_patent_df(df)
    ranked = rank_patents_semantic(query, df, top_k=30)
    ranked = add_explanations(ranked, query)
    trend = year_trend(ranked)
    terms = top_terms(ranked)

    out = export_run(query, ranked, trend, terms, top_k=30)
    print(out)
