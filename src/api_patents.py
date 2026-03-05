"""Patent search client for The Lens public export endpoint."""

import io
import re
from typing import Any

import pandas as pd
import requests


LENS_PATENT_SEARCH_PAGE = "https://www.lens.org/lens/search/patent/list"
LENS_EXPORT_ENDPOINT = "https://www.lens.org/lens/export/patent"
TIMEOUT_SECONDS = 30
LENS_FIELDS = [
    "PUBLICATION_KEY",
    "LENS_ID",
    "TITLE",
    "ABSTRACT",
    "PUBLICATION_DATE",
    "PUBLICATION_YEAR",
    "APPLICANTS",
    "OWNERS",
]
COMPANY_CANDIDATE_COLUMNS = [
    "Assignee",
    "Assignees",
    "Owner",
    "Owners",
    "Applicant",
    "Applicants",
    "Assignee Organization",
    "Assignee Name",
    "Owner Name",
    "Applicant Name",
    "Applicants/Assignees",
    "Current Assignee",
]
PUBLICATION_NO_CANDIDATE_COLUMNS = [
    "Publication Number",
    "Publication No",
    "Publication",
    "Publication Key",
]
DOC_TYPE_CANDIDATE_COLUMNS = [
    "Document Type",
    "Doc Type",
    "Type",
]
LEGAL_STATUS_CANDIDATE_COLUMNS = [
    "Legal Status",
    "Status",
]
RESULT_COLUMNS = [
    "patent_number",
    "patent_title",
    "patent_abstract",
    "patent_date",
    "assignee_organization",
    "company",
    "patent_url",
    "publication_no",
    "doc_type",
    "legal_status",
    "source",
]


def _short_response_text(response: requests.Response, max_len: int = 300) -> str:
    """Return a compact excerpt of the response body for error messages."""
    return (response.text or "").strip().replace("\n", " ")[:max_len]


def _require_http_200(response: requests.Response, context: str) -> None:
    """Raise RuntimeError when the HTTP response is not 200."""
    if response.status_code == 200:
        return

    detail = _short_response_text(response)
    raise RuntimeError(
        f"{context} failed with HTTP {response.status_code}. Response: {detail}"
    )


def _require_csv(response: requests.Response) -> None:
    """Raise RuntimeError when the response is not CSV."""
    content_type = (response.headers.get("content-type") or "").lower()
    if "text/csv" in content_type:
        return

    detail = _short_response_text(response)
    raise RuntimeError(
        "Unexpected Lens response format. "
        f"Expected CSV but got '{content_type or 'unknown'}'. "
        f"Response: {detail}"
    )


def _to_text(value: Any) -> str:
    """Convert values to a clean string while handling missing values."""
    if pd.isna(value):
        return ""
    return str(value).strip()


def _pick_patent_number(row: pd.Series) -> str:
    publication_key = _to_text(row.get("Publication Key"))
    lens_id = _to_text(row.get("Lens ID"))
    return publication_key or lens_id


def _pick_patent_date(row: pd.Series) -> str:
    publication_date = _to_text(row.get("Publication Date"))
    publication_year = _to_text(row.get("Publication Year"))
    return publication_date or publication_year


def _first_name(value: str) -> str:
    parts = re.split(r"[;|,]", value)
    for part in parts:
        cleaned = part.strip()
        if cleaned:
            return cleaned
    return ""


def _pick_company(row: pd.Series) -> str:
    for col in COMPANY_CANDIDATE_COLUMNS:
        if col not in row:
            continue
        value = _to_text(row.get(col))
        if not value:
            continue
        company = _first_name(value)
        if company:
            return company
    return "unknown"


def _pick_first_value(row: pd.Series, candidates: list[str]) -> str:
    for col in candidates:
        if col not in row:
            continue
        value = _to_text(row.get(col))
        if value:
            return value
    return ""


def _build_patent_url(patent_number: str) -> str:
    number = patent_number.strip()
    if not number:
        return ""
    return f"https://www.lens.org/lens/patent/{number}"


def search_patents(query: str, n: int = 20) -> pd.DataFrame:
    """Search patents from The Lens export endpoint and return normalized results."""
    n = int(n)
    if n <= 0:
        return pd.DataFrame(columns=RESULT_COLUMNS)

    if not query or not query.strip():
        raise ValueError("query must be a non-empty string")

    query = query.strip()
    session = requests.Session()

    try:
        # Warm up the session first to obtain Lens session cookies.
        warmup = session.get(
            LENS_PATENT_SEARCH_PAGE,
            params={"q": query},
            timeout=TIMEOUT_SECONDS,
        )
        _require_http_200(warmup, "Lens warm-up request")

        response = session.post(
            LENS_EXPORT_ENDPOINT,
            params={"q": query, "n": n},
            json={"size": n, "from": 0, "fields": LENS_FIELDS},
            headers={"Content-Type": "application/json"},
            timeout=TIMEOUT_SECONDS,
        )
        _require_http_200(response, "Lens export request")
        _require_csv(response)
    except requests.RequestException as exc:
        raise RuntimeError(f"Lens request failed: {exc}") from exc

    try:
        raw = pd.read_csv(io.StringIO(response.text))
    except Exception as exc:
        raise RuntimeError(f"Failed to parse Lens CSV response: {exc}") from exc

    if raw.empty:
        return pd.DataFrame(columns=RESULT_COLUMNS)

    patent_numbers = raw.apply(_pick_patent_number, axis=1)
    companies = raw.apply(_pick_company, axis=1)

    result = pd.DataFrame(
        {
            "patent_number": patent_numbers,
            "patent_title": raw.get("Title", pd.Series(dtype=str)).apply(_to_text),
            "patent_abstract": raw.get("Abstract", pd.Series(dtype=str)).apply(_to_text),
            "patent_date": raw.apply(_pick_patent_date, axis=1),
            "assignee_organization": companies.where(companies != "", "unknown"),
            "company": companies.where(companies != "", "unknown"),
            "patent_url": patent_numbers.apply(_build_patent_url),
            "publication_no": raw.apply(
                lambda row: _pick_first_value(row, PUBLICATION_NO_CANDIDATE_COLUMNS),
                axis=1,
            ),
            "doc_type": raw.apply(
                lambda row: _pick_first_value(row, DOC_TYPE_CANDIDATE_COLUMNS),
                axis=1,
            ),
            "legal_status": raw.apply(
                lambda row: _pick_first_value(row, LEGAL_STATUS_CANDIDATE_COLUMNS),
                axis=1,
            ),
            "source": "The Lens",
        }
    )

    return result.head(n).reset_index(drop=True)


if __name__ == "__main__":
    df = search_patents("wastewater polymer")
    print(df.head())
