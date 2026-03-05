# IP Patent Insight & Automation

## Short Description
IP Patent Insight & Automation is a prototype dashboard for prior-art screening and technology intelligence using patent data from The Lens.  
Users can search by topic, automatically rank patents by semantic relevance, and review explainable keyword signals for faster decision-making.  
The app combines retrieval, ranking, explainability, and analytics in one Streamlit interface.

## Features
- Patent retrieval from The Lens
- Semantic similarity ranking with sentence embeddings
- Explainable relevance keywords (`why_terms`)
- Interactive Streamlit dashboard for non-technical users
- Analytics: trend by year, top companies, score statistics, top terms
- Exportable result bundles for reporting and audit trail

## System Architecture / Workflow
```text
User Query
   |
   v
Retrieve Patents (The Lens)
   |
   v
Preprocess & Clean Data
   |
   v
Semantic Ranking (Sentence Transformers)
   |
   v
Explainability (why_terms)
   |
   v
Insights (Trend, Companies, Terms, Scores)
   |
   v
Streamlit Dashboard + Export
```

## Demo Screenshots
![Interface](assets/screenshots/interface.png)

![Search Results](assets/screenshots/search_results.png)

![Insights Dashboard](assets/screenshots/insights_dashboard.png)

## Installation
```powershell
# Create and activate virtual environment (Windows PowerShell)
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# Install dependencies
python -m pip install -r requirements.txt
```

## Usage
```powershell
# Run the Streamlit app
python -m streamlit run app.py
```

## Example Query
Use a query such as:

```text
wastewater polymer
```

The system will retrieve candidate patents, rank them by semantic relevance, and show explanations plus analytics.

## Project Structure
```text
patent_prior_screening/
|-- app.py
|-- src/
|   |-- api_patents.py
|   |-- preprocess.py
|   |-- similarity.py
|   |-- explain.py
|   |-- enrich_lens.py
|   |-- analytics.py
|   `-- export.py
|-- tools/
|   `-- take_screenshots.py
`-- assets/
    `-- screenshots/
```

## Tech Stack
- Python
- Streamlit
- Sentence Transformers
- Pandas
- Requests

## Future Improvements
- Add pagination and broader retrieval coverage
- Support authenticated Lens API mode (optional)
- Improve company/entity normalization
- Add monitoring and alerting for pipeline health

## License
TBD
