"""Lightweight Lens page enrichment for missing patent metadata."""

from __future__ import annotations

import re
import time

import pandas as pd
import requests


PUBLICATION_PATTERNS = [
    re.compile(
        r"\b(?:US|EP|WO|CN|JP|KR|DE|FR|GB|AU|CA)\s+\d[\d/\- ]{3,}\s+[A-Z]\d?\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\bWO\s+\d{4}/\d{4,}\s+[A-Z]\d?\b",
        re.IGNORECASE,
    ),
]
DOC_TYPE_PATTERN = re.compile(r"\b(Granted Patent|Patent Application)\b", re.IGNORECASE)
LEGAL_STATUS_PATTERN = re.compile(r"\b(Active|Pending|Discontinued)\b", re.IGNORECASE)


def _clean_value(value: str) -> str:
    return (value or "").strip()


def _prepare_page_text(html: str) -> str:
    """Keep a lightweight text-only slice focused on early page content."""
    chunk = html[:250000]
    chunk = re.sub(r"(?is)<script.*?>.*?</script>", " ", chunk)
    chunk = re.sub(r"(?is)<style.*?>.*?</style>", " ", chunk)
    chunk = re.sub(r"(?s)<[^>]+>", " ", chunk)
    return re.sub(r"\s+", " ", chunk).strip()


def _extract_publication_no(text: str) -> str:
    for pattern in PUBLICATION_PATTERNS:
        match = pattern.search(text)
        if match:
            return _clean_value(match.group(0).upper())
    return ""


def _extract_doc_type(text: str) -> str:
    match = DOC_TYPE_PATTERN.search(text)
    if not match:
        return ""
    value = _clean_value(match.group(1))
    if value.lower() == "granted patent":
        return "Granted Patent"
    return "Patent Application"


def _infer_doc_type_from_publication_no(publication_no: str) -> str:
    """Infer doc type from kind code in publication number when possible."""
    pub = _clean_value(publication_no).upper()
    if not pub:
        return ""

    parts = pub.split()
    if not parts:
        return ""

    kind = parts[-1]
    if not kind:
        return ""

    first = kind[0]
    if first == "A":
        return "Patent Application"
    if "B" <= first <= "Z":
        return "Granted Patent"
    return ""


def _normalize_doc_type(doc_type: str, publication_no: str) -> str:
    inferred = _infer_doc_type_from_publication_no(publication_no)
    if inferred:
        return inferred

    value = _clean_value(doc_type).lower()
    if value == "granted patent":
        return "Granted Patent"
    if value == "patent application":
        return "Patent Application"
    return ""


def _extract_legal_status(text: str) -> str:
    match = LEGAL_STATUS_PATTERN.search(text)
    if not match:
        return ""
    value = _clean_value(match.group(1))
    return value.capitalize()


def enrich_from_lens_page(
    df: pd.DataFrame, max_rows: int = 20, sleep_sec: float = 0.0
) -> pd.DataFrame:
    """Fill missing publication/doc/status fields by scraping Lens patent pages."""
    if not isinstance(df, pd.DataFrame):
        raise TypeError("df must be a pandas DataFrame")

    enriched = df.copy()
    for col in ["publication_no", "doc_type", "legal_status"]:
        if col not in enriched.columns:
            enriched[col] = ""

    if "patent_url" not in enriched.columns or enriched.empty:
        return enriched

    max_rows = max(int(max_rows), 0)
    if max_rows == 0:
        return enriched

    session = requests.Session()
    headers = {
        "User-Agent": (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
            "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/122.0 Safari/537.36"
        )
    }

    head_index = enriched.head(max_rows).index
    for idx in head_index:
        row = enriched.loc[idx]

        existing_pub = _clean_value(str(row.get("publication_no", "")))
        existing_doc = _clean_value(str(row.get("doc_type", "")))
        normalized_doc = _normalize_doc_type(existing_doc, existing_pub)
        if normalized_doc and normalized_doc != existing_doc:
            enriched.at[idx, "doc_type"] = normalized_doc
            row = enriched.loc[idx]

        missing_any = any(
            _clean_value(str(row.get(col, ""))) == ""
            for col in ["publication_no", "doc_type", "legal_status"]
        )
        if not missing_any:
            continue

        url = _clean_value(str(row.get("patent_url", "")))
        if not url:
            continue

        try:
            response = session.get(url, timeout=12, headers=headers)
            if response.status_code != 200:
                continue
            page_text = _prepare_page_text(response.text)
        except requests.RequestException:
            continue

        publication_no = _extract_publication_no(page_text)
        doc_type = _normalize_doc_type(_extract_doc_type(page_text), publication_no)
        legal_status = _extract_legal_status(page_text)

        if publication_no and _clean_value(str(row.get("publication_no", ""))) == "":
            enriched.at[idx, "publication_no"] = publication_no
        if doc_type:
            enriched.at[idx, "doc_type"] = doc_type
        if legal_status and _clean_value(str(row.get("legal_status", ""))) == "":
            enriched.at[idx, "legal_status"] = legal_status

        if sleep_sec > 0:
            time.sleep(float(sleep_sec))

    return enriched
