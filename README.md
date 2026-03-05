# IP Patent Insight & Automation (Prototype)

A practical prototype for faster prior-art screening and IP triage.

## What this is

`patent_prior_screening` is a workflow prototype that retrieves patent data from The Lens export endpoint, ranks relevance using semantic similarity, adds explainability (`why_terms`), enriches metadata (`publication_no`, `doc_type`, `legal_status`), generates analytics, and exports run bundles for auditability. The project includes a non-technical, executive-friendly Streamlit dashboard.

## Key features

- Patent retrieval from The Lens public export endpoint
- Semantic ranking using `sentence-transformers` + cosine similarity
- Explainability via `why_terms` (term-based rationale)
- Metadata enrichment (best-effort): `publication_no`, `doc_type`, `legal_status`
- Analytics: year trend, top terms, top companies
- Export bundle: `ranked_patents.csv` + `summary.json` + `run_log.csv`
- Streamlit dashboard for end-to-end usage

## Architecture

```text
Query -> Retrieval -> Preprocess -> Rank -> Explain -> Enrich -> Analytics -> Export -> Streamlit UI
```

## Screenshots

> Place screenshots under `assets/screenshots/`.

![Dashboard - Results](assets/screenshots/dashboard_results.png)

![Dashboard - Insights](assets/screenshots/dashboard_insights.png)

![Export bundle](assets/screenshots/export_bundle.png)

## Setup

Windows PowerShell:

```powershell
# 1) Create virtual environment
python -m venv .venv

# 2) Activate
.\.venv\Scripts\Activate.ps1

# 3) Install dependencies
python -m pip install -r requirements.txt
```

Optional environment variable:

- `HF_TOKEN` can be set for authenticated Hugging Face model downloads (optional).
- Example (PowerShell):

```powershell
$env:HF_TOKEN = "your_token_here"
```

## Run

CLI smoke tests:

```powershell
python -m src.similarity
python -m src.explain
python -m src.analytics
python -m src.export
```

Run Streamlit UI:

```powershell
python -m streamlit run app.py
```

## Output artifacts

Each export run writes to:

- `outputs/exports/<run_id>/ranked_patents.csv`
  - Top ranked patent rows for sharing and review
- `outputs/exports/<run_id>/summary.json`
  - Query metadata, score stats, optional trend/term/company summaries
- `outputs/exports/run_log.csv`
  - Append-only audit trail across runs (`timestamp`, `run_id`, query, file paths)

## Notes & limitations

- Ranking quality is limited to the fetched subset (`n_results`), not the full global patent universe.
- Metadata enrichment is best-effort and scrapes Lens patent pages only for top rows.
- External rate limits and unauthenticated model/API downloads can produce warnings or slower first-run behavior.

## Roadmap

- Add retrieval pagination for broader recall
- Support optional authenticated Lens API integration
- Improve company normalization and entity consolidation
- Add monitoring/alerts for pipeline health and failures

## Contributing

Contributions are welcome. Please open an issue first for major changes so scope and approach can be aligned.

## License

TBD
