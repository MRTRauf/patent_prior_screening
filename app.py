"""Executive-friendly Streamlit UI for patent insight workflows."""

from __future__ import annotations

import re

import pandas as pd
import streamlit as st

from src.analytics import score_stats, top_terms, year_trend
from src.api_patents import search_patents
from src.enrich_lens import enrich_from_lens_page
from src.explain import add_explanations
from src.export import export_run
from src.preprocess import prepare_patent_df
from src.similarity import rank_patents_semantic


def inject_css() -> None:
    st.markdown(
        """
        <style>
        h1 {
            color: #222222;
            font-weight: 700;
        }
        h2, h3 {
            color: #E53935;
        }
        .kpi-card {
            border: 2px solid #E53935;
            border-radius: 10px;
            padding: 15px;
            background-color: #FFFFFF;
        }
        .section-header {
            color: #E53935;
            font-weight: 600;
        }
        .link-list {
            border-left: 3px solid #E53935;
            padding-left: 0.8rem;
            margin-top: 0.35rem;
        }
        div[data-testid="stMetric"] {
            border: 2px solid #E53935;
            border-radius: 10px;
            background-color: #FFFFFF;
            padding: 8px 10px;
        }
        div[data-testid="stMetricLabel"] p {
            color: #222222 !important;
        }
        div[data-testid="stMetricValue"] {
            color: #222222 !important;
        }
        button[data-baseweb="tab"] {
            color: #444444;
        }
        button[data-baseweb="tab"][aria-selected="true"] {
            color: #E53935 !important;
            border-bottom: 2px solid #E53935 !important;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


@st.cache_data(show_spinner=False)
def fetch_and_prepare(query: str, n_results: int) -> pd.DataFrame:
    raw = search_patents(query, n=n_results)
    return prepare_patent_df(raw)


def badge_status(status: str) -> str:
    s = (status or "").strip().lower()
    if s == "active":
        return "🟢 Active"
    if s == "pending":
        return "🟡 Pending"
    if s in {"discontinued", "inactive", "lapsed"}:
        return "🔴 Discontinued"
    if not s:
        return "⚪ Unknown"
    return f"⚪ {status}"


def badge_type(doc_type: str, publication_no: str) -> str:
    pub = (publication_no or "").upper()
    if any(kind in pub for kind in [" B1", " B2", " C1", " C2"]):
        return "✅ Granted"
    if any(kind in pub for kind in [" A1", " A2"]) or pub.endswith(" A"):
        return "📝 Application"

    t = (doc_type or "").strip().lower()
    if "granted" in t:
        return "✅ Granted"
    if "application" in t:
        return "📝 Application"
    if not t:
        return "❔ Unknown"
    return doc_type


def clean_company_name(value: str) -> str:
    text = (value or "").strip()
    text = re.sub(r"\s*\(\d{4}-\d{2}-\d{2}\)\s*", "", text)
    return text.strip() or "unknown"


def ensure_display_columns(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    required = [
        "company",
        "patent_number",
        "patent_title",
        "publication_no",
        "doc_type",
        "legal_status",
        "patent_date",
        "score",
        "why_terms",
        "patent_url",
    ]
    for col in required:
        if col not in out.columns:
            out[col] = ""

    out["company"] = out["company"].fillna("").astype(str).apply(clean_company_name)
    out["patent_number"] = out["patent_number"].fillna("").astype(str).str.strip()
    out["publication_no"] = out["publication_no"].fillna("").astype(str).str.strip()
    out["doc_type"] = out["doc_type"].fillna("").astype(str).str.strip()
    out["legal_status"] = out["legal_status"].fillna("").astype(str).str.strip()
    out["patent_title"] = out["patent_title"].fillna("").astype(str).str.strip()
    out["patent_date"] = out["patent_date"].fillna("").astype(str).str.strip()
    out["why_terms"] = out["why_terms"].fillna("").astype(str).str.strip()
    out["patent_url"] = out["patent_url"].fillna("").astype(str).str.strip()
    out["score"] = pd.to_numeric(out["score"], errors="coerce")
    missing_url = out["patent_url"] == ""
    out.loc[missing_url, "patent_url"] = out.loc[missing_url, "patent_number"].apply(
        lambda p: f"https://www.lens.org/lens/patent/{p}" if str(p).strip() else ""
    )

    out["title_short"] = out["patent_title"].apply(
        lambda t: t[:90] + "…" if len(t) > 90 else t
    )
    out["type_badge"] = out.apply(
        lambda row: badge_type(row.get("doc_type", ""), row.get("publication_no", "")),
        axis=1,
    )
    out["legal_badge"] = out["legal_status"].apply(badge_status)
    out["link"] = out["patent_url"].apply(
        lambda u: f"[Open]({u})" if isinstance(u, str) and u else ""
    )

    return out


def top_companies(df: pd.DataFrame) -> pd.DataFrame:
    companies = df["company"].fillna("").astype(str).str.strip()
    companies = companies[(companies != "") & (companies.str.lower() != "unknown")]
    if companies.empty:
        return pd.DataFrame(columns=["company", "count"])

    top_df = companies.value_counts().head(10).reset_index()
    top_df.columns = ["company", "count"]
    return top_df


def main() -> None:
    st.set_page_config(page_title="IP Patent Insight & Automation", layout="wide")
    inject_css()

    st.title("IP Patent Insight & Automation")
    st.caption(
        "Prototype dashboard for fast patent triage with semantic ranking, explainability, "
        "and exportable decision bundles."
    )

    with st.sidebar:
        st.header("Search Controls")
        query = st.text_input("Query", value="wastewater polymer")
        n_results = st.slider("Results to fetch", min_value=20, max_value=200, value=100)
        top_k_display = st.slider("Rows to display", min_value=5, max_value=50, value=20)
        show_lens_id = st.checkbox("Show internal Lens ID (patent_number)", value=False)
        search_clicked = st.button("Search", type="primary")

    if "ranked" not in st.session_state:
        st.session_state.ranked = None
        st.session_state.trend = None
        st.session_state.terms = None
        st.session_state.stats = {}
        st.session_state.query = ""
        st.session_state.n_fetched = 0
        st.session_state.export_info = None

    if search_clicked:
        if not query.strip():
            st.error("Please enter a query.")
        else:
            try:
                with st.spinner("Running search pipeline..."):
                    prepared = fetch_and_prepare(query.strip(), int(n_results))
                    ranked = rank_patents_semantic(query.strip(), prepared, top_k=None)
                    ranked = add_explanations(ranked, query.strip())
                    ranked = enrich_from_lens_page(ranked, max_rows=int(top_k_display))
                    trend = year_trend(ranked)
                    terms = top_terms(ranked)
                    stats = score_stats(ranked)

                st.session_state.ranked = ranked
                st.session_state.trend = trend
                st.session_state.terms = terms
                st.session_state.stats = stats
                st.session_state.query = query.strip()
                st.session_state.n_fetched = int(len(prepared))
                st.session_state.export_info = None
            except Exception as exc:  # noqa: BLE001
                st.error(f"Pipeline failed: {exc}")

    ranked = st.session_state.ranked
    if ranked is None:
        st.info("Set your query and click Search.")
        return

    trend = st.session_state.trend
    terms = st.session_state.terms
    stats = st.session_state.stats

    ranked = ensure_display_columns(ranked)
    if "patent_url" not in ranked.columns or ranked["patent_url"].isna().all():
        ranked["patent_url"] = (
            "https://www.lens.org/lens/patent/" + ranked["patent_number"].astype(str)
        )
    df_show = ranked.head(int(top_k_display)).copy()

    df_show["patent_title"] = df_show["title_short"]
    df_show["score"] = pd.to_numeric(df_show["score"], errors="coerce").round(4)
    table_cols = [
        "company",
        "patent_title",
        "type_badge",
        "legal_badge",
        "patent_date",
        "score",
        "why_terms",
        "patent_url",
    ]
    df_show = df_show[table_cols]

    valid_scores = ranked["score"].dropna()
    top_score = float(valid_scores.max()) if not valid_scores.empty else 0.0
    mean_score = float(valid_scores.mean()) if not valid_scores.empty else 0.0
    company_series = ranked["company"].fillna("").astype(str).str.strip()
    company_count = int(
        company_series[
            (company_series != "") & (company_series.str.lower() != "unknown")
        ].nunique()
    )

    kpi_cols = st.columns(4)
    with kpi_cols[0]:
        st.metric("Total fetched", str(st.session_state.n_fetched))
    with kpi_cols[1]:
        st.metric("Top score", f"{top_score:.3f}")
    with kpi_cols[2]:
        st.metric("Mean score", f"{mean_score:.3f}")
    with kpi_cols[3]:
        st.metric("#Companies", str(company_count))

    tab_results, tab_insights, tab_export = st.tabs(["Results", "Insights", "Export"])

    with tab_results:
        st.markdown('<div class="section-header">Top Ranked Patents</div>', unsafe_allow_html=True)
        st.data_editor(
            df_show,
            use_container_width=True,
            hide_index=True,
            disabled=True,
            column_config={
                "patent_url": st.column_config.LinkColumn(
                    "Link",
                    help="Open the patent on Lens",
                    display_text="Open",
                )
            },
        )

        st.markdown(
            '<div class="section-header">Badge Legend</div>',
            unsafe_allow_html=True,
        )
        st.markdown(
            "- **Type:** ✅ Granted, 📝 Application, ❔ Unknown\n"
            "- **Status:** 🟢 Active, 🟡 Pending, 🔴 Discontinued, ⚪ Unknown"
        )

        st.markdown(
            '<div class="section-header">Quick Links (Top 10)</div>',
            unsafe_allow_html=True,
        )
        st.markdown('<div class="link-list">', unsafe_allow_html=True)
        top_urls: list[str] = []
        for i, row in df_show.head(10).iterrows():
            company = row.get("company", "unknown")
            score = row.get("score")
            score_text = "n/a" if pd.isna(score) else f"{float(score):.3f}"

            full_row = ranked.loc[i] if i in ranked.index else row
            title = str(full_row.get("patent_title", "")).strip()
            url = str(full_row.get("patent_url", "")).strip()
            pub_value = str(full_row.get("publication_no", "")).strip()
            pub = pub_value if pub_value else str(full_row.get("patent_number", "")).strip()
            link = f"[Open]({url})" if url else "No URL"
            if url:
                top_urls.append(url)

            st.markdown(
                f"- **{company}** — `{pub}` — {title} (score {score_text}) — {link}"
            )
        st.markdown("</div>", unsafe_allow_html=True)

        if st.button("Copy top links as text"):
            st.code("\n".join(top_urls), language="text")

    with tab_insights:
        left, right = st.columns([1.1, 1])
        with left:
            st.markdown('<div class="section-header">Year Trend</div>', unsafe_allow_html=True)
            if isinstance(trend, pd.DataFrame) and not trend.empty:
                chart_df = trend[["year", "count"]].copy().sort_values("year")
                st.line_chart(chart_df.set_index("year")["count"], color="#E53935")
            else:
                st.info("No year trend available.")

            st.markdown('<div class="section-header">Top Terms</div>', unsafe_allow_html=True)
            if isinstance(terms, pd.DataFrame) and not terms.empty:
                st.dataframe(
                    terms[["term", "weight"]].head(15),
                    hide_index=True,
                    use_container_width=True,
                )
            else:
                st.info("No term insights available.")

        with right:
            st.markdown('<div class="section-header">Score Stats</div>', unsafe_allow_html=True)
            if stats:
                stats_df = pd.DataFrame(
                    [
                        ["Min", f"{stats.get('min', 0.0):.4f}"],
                        ["Mean", f"{stats.get('mean', 0.0):.4f}"],
                        ["Median", f"{stats.get('median', 0.0):.4f}"],
                        ["Max", f"{stats.get('max', 0.0):.4f}"],
                    ],
                    columns=["Metric", "Value"],
                )
                st.dataframe(stats_df, hide_index=True, use_container_width=True)
            else:
                st.info("No score stats available.")

            st.markdown(
                '<div class="section-header">Top Companies</div>',
                unsafe_allow_html=True,
            )
            top_companies_df = top_companies(ranked)
            if not top_companies_df.empty:
                st.dataframe(top_companies_df, hide_index=True, use_container_width=True)
            else:
                st.info("No company concentration data available.")

    with tab_export:
        st.markdown('<div class="section-header">Export Bundle</div>', unsafe_allow_html=True)
        if st.button("Export bundle"):
            try:
                info = export_run(
                    st.session_state.query,
                    ranked,
                    trend,
                    terms,
                    top_k=50,
                )
                st.session_state.export_info = info
            except Exception as exc:  # noqa: BLE001
                st.error(f"Export failed: {exc}")

        if st.session_state.export_info:
            st.success("Bundle exported successfully.")
            st.json(st.session_state.export_info)

        st.download_button(
            "Download top results (CSV)",
            data=df_show.to_csv(index=False),
            file_name="top_patents.csv",
            mime="text/csv",
        )


if __name__ == "__main__":
    main()
