"""Preprocessing helpers for patent search results."""

import pandas as pd


TEXT_COLUMNS = ["patent_title", "patent_abstract"]
LENS_PATENT_URL_PREFIX = "https://www.lens.org/lens/patent/"
METADATA_COLUMNS = ["publication_no", "doc_type", "legal_status"]


def _normalize_text(series: pd.Series) -> pd.Series:
    """Lowercase text and collapse repeated whitespace."""
    return series.astype(str).str.lower().str.replace(r"\s+", " ", regex=True).str.strip()


def clean_company_name(series: pd.Series) -> pd.Series:
    """Remove date suffixes like '(YYYY-MM-DD)' from company strings."""
    cleaned = series.astype(str).str.replace(
        r"\s*\(\d{4}-\d{2}-\d{2}\)\s*",
        "",
        regex=True,
    )
    return cleaned.str.strip()


def prepare_patent_df(df: pd.DataFrame) -> pd.DataFrame:
    """Clean and prepare patent rows before similarity ranking."""
    if not isinstance(df, pd.DataFrame):
        raise TypeError("df must be a pandas DataFrame")

    cleaned = df.copy()

    for col in TEXT_COLUMNS:
        if col not in cleaned.columns:
            cleaned[col] = ""

    if "company" not in cleaned.columns:
        if "assignee_organization" in cleaned.columns:
            cleaned["company"] = cleaned["assignee_organization"]
        else:
            cleaned["company"] = "unknown"

    if "patent_url" not in cleaned.columns:
        if "patent_number" in cleaned.columns:
            numbers = cleaned["patent_number"].fillna("").astype(str).str.strip()
            cleaned["patent_url"] = numbers.apply(
                lambda value: f"{LENS_PATENT_URL_PREFIX}{value}" if value else ""
            )
        else:
            cleaned["patent_url"] = ""

    for col in METADATA_COLUMNS:
        if col not in cleaned.columns:
            cleaned[col] = ""

    cleaned = cleaned.fillna("")
    cleaned["company"] = clean_company_name(cleaned["company"])
    cleaned.loc[cleaned["company"] == "", "company"] = "unknown"

    if "patent_number" in cleaned.columns:
        numbers = cleaned["patent_number"].fillna("").astype(str).str.strip()
        cleaned["patent_url"] = cleaned["patent_url"].astype(str).str.strip()
        needs_url = cleaned["patent_url"] == ""
        cleaned.loc[needs_url, "patent_url"] = numbers[needs_url].apply(
            lambda value: f"{LENS_PATENT_URL_PREFIX}{value}" if value else ""
        )

    cleaned["search_text"] = (
        cleaned["patent_title"].astype(str) + " " + cleaned["patent_abstract"].astype(str)
    )

    cleaned["patent_title"] = _normalize_text(cleaned["patent_title"])
    cleaned["patent_abstract"] = _normalize_text(cleaned["patent_abstract"])
    cleaned["search_text"] = _normalize_text(cleaned["search_text"])

    if "patent_number" in cleaned.columns:
        cleaned = cleaned.drop_duplicates(subset=["patent_number"])
    else:
        cleaned = cleaned.drop_duplicates(subset=["patent_title"])

    return cleaned.reset_index(drop=True)


if __name__ == "__main__":
    from src.api_patents import search_patents

    df = search_patents("wastewater polymer", n=50)
    df = prepare_patent_df(df)

    print(df[["patent_title", "search_text"]].head(5).to_string(index=False))
