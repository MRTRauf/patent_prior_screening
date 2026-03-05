from __future__ import annotations

import ast
from pathlib import Path
from typing import Any

from docx import Document

PROJECT_ROOT = Path(__file__).resolve().parents[1]
TARGET_FILES = [
    "src/api_patents.py",
    "src/preprocess.py",
    "src/similarity.py",
    "src/explain.py",
    "src/enrich_lens.py",
    "src/analytics.py",
    "src/export.py",
    "app.py",
]

ARCHITECTURE_FLOW = (
    "Query -> Retrieval -> Preprocess -> Rank -> Explain -> Enrich -> "
    "Analytics -> Export -> Streamlit UI"
)

SECTION_TITLES = {
    "en": {
        "purpose": "1. Purpose",
        "pipeline": "2. Where It Sits In The Pipeline",
        "io": "3. Inputs & Outputs",
        "functions": "4. Main Functions",
        "blocks": "5. Code Blocks",
        "failures": "6. Common Failure Modes + Debug Tips",
        "interview": "7. What To Say In Interview",
    },
    "id": {
        "purpose": "1. Tujuan",
        "pipeline": "2. Posisi di Pipeline",
        "io": "3. Input & Output",
        "functions": "4. Fungsi Utama",
        "blocks": "5. Blok Kode",
        "failures": "6. Kegagalan Umum + Cara Debug",
        "interview": "7. Yang Bisa Disampaikan Saat Interview",
    },
}

NOTES_EN: dict[str, dict[str, Any]] = {
    "src/api_patents.py": {
        "purpose": "Retrieves patent records from The Lens export endpoint without API token, then normalizes rows into a stable dataframe schema.",
        "pipeline": "Called first by the Streamlit app and CLI test blocks. Its output feeds preprocess, ranking, explainability, analytics, and export layers.",
        "io": [
            "Input: query string and n limit.",
            "Output columns: patent_number, patent_title, patent_abstract, patent_date, assignee_organization, company, patent_url, publication_no, doc_type, legal_status, source.",
            "Internal variables: Lens endpoint URLs, CSV field lists, company/doc/legal candidate columns.",
        ],
        "failures": [
            "HTTP 4xx/5xx or Lens anti-bot response; debug by printing status code and response snippet.",
            "Unexpected content-type (non-CSV) or malformed CSV; debug by inspecting first 300 chars of payload.",
            "Missing publication/company columns; debug by logging raw CSV headers before normalization.",
        ],
        "interview": [
            "This module makes external retrieval deterministic so downstream scoring is consistent.",
            "Business value: it converts raw third-party data into analysis-ready records with URLs and ownership context.",
            "It isolates network and schema risk in one place, making the rest of the pipeline easier to maintain.",
        ],
    },
    "src/preprocess.py": {
        "purpose": "Cleans text fields, fills missing columns, normalizes search_text, and deduplicates patent rows before semantic ranking.",
        "pipeline": "Consumes api_patents output and passes cleaned dataframe into similarity/explain/analytics stages.",
        "io": [
            "Input columns expected: patent_title, patent_abstract, patent_number, company, patent_url and optional metadata.",
            "Output adds/ensures: search_text, company, patent_url, publication_no, doc_type, legal_status.",
            "Dedup priority: patent_number first, fallback patent_title.",
        ],
        "failures": [
            "String coercion can hide upstream type errors; debug by checking dtypes before/after prepare_patent_df.",
            "Aggressive lowercase affects display text; debug by comparing raw title vs cleaned title in samples.",
            "Duplicate removal may drop expected rows; debug by counting duplicates on patent_number.",
        ],
        "interview": [
            "This module protects model quality by making text consistent before embeddings.",
            "Business value: less noisy input means higher ranking precision and fewer false positives.",
            "It also standardizes metadata availability, reducing UI/export edge-case failures.",
        ],
    },
    "src/similarity.py": {
        "purpose": "Computes semantic similarity scores between query and patent text using SentenceTransformers with title/full-text blended scoring.",
        "pipeline": "Called after preprocessing. Produces ranked dataframe consumed by explainability, analytics, enrichment, and UI tables.",
        "io": [
            "Input: query_text, dataframe with patent_title and patent_abstract.",
            "Output: score_title, score_full, score plus sorted rows.",
            "Supports top_k slicing and configurable text_col generation.",
        ],
        "failures": [
            "Missing sentence-transformers dependency; debug by running import test and installing package.",
            "Model load latency on first call; debug by timing first vs second run.",
            "Empty/invalid query raises ValueError; debug by checking user input sanitization in UI.",
        ],
        "interview": [
            "This is the ranking engine that converts text relevance into a measurable score.",
            "Business value: prioritizes analyst attention on the most relevant patents first.",
            "Weighted title/full scoring balances concise signal and detailed context.",
        ],
    },
    "src/explain.py": {
        "purpose": "Generates lightweight term-based rationale (why_terms) so ranked results are interpretable for users.",
        "pipeline": "Runs after similarity ranking. Its why_terms are shown in the UI and included in exported bundles.",
        "io": [
            "Input: ranked dataframe, query text, optional text_col.",
            "Output: dataframe with why_terms.",
            "Uses TF-IDF on query + top documents with generic-term filtering.",
        ],
        "failures": [
            "Empty vocabulary in TF-IDF when text is too sparse; debug by printing top_m corpus samples.",
            "Over-generic terms can leak through if vocabulary changes; debug by tuning GENERIC_TERMS.",
            "Large top_m can increase latency; debug by profiling vectorizer fit time.",
        ],
        "interview": [
            "This module improves trust by showing why each patent scored high.",
            "Business value: reduces black-box concerns and accelerates expert validation.",
            "It provides quick, explainable evidence without adding heavy model complexity.",
        ],
    },
    "src/enrich_lens.py": {
        "purpose": "Enriches missing publication/doc/legal metadata by scraping Lens patent pages with regex-based extraction.",
        "pipeline": "Used after explainability (and often just for displayed rows) to improve UI/report completeness without full API token access.",
        "io": [
            "Input: dataframe containing patent_url and metadata fields.",
            "Output: same dataframe with filled publication_no/doc_type/legal_status where possible.",
            "Controls: max_rows and sleep_sec for throughput/rate-limit balance.",
        ],
        "failures": [
            "Rate limiting / non-200 responses from Lens pages; debug by logging URL + status code.",
            "Regex mismatch due HTML changes; debug by saving sample page text and re-testing patterns.",
            "Doc type misclassification if kind code ambiguous; debug with publication_no normalization rules.",
        ],
        "interview": [
            "This module is a pragmatic enrichment layer when official API access is limited.",
            "Business value: improves decision metadata (status/type/publication) visible to executives.",
            "It is intentionally lightweight and bounded by max_rows to control latency.",
        ],
    },
    "src/analytics.py": {
        "purpose": "Builds lightweight insight artifacts: year trend, top terms, and score statistics from ranked results.",
        "pipeline": "Runs after ranking/explain and feeds both Streamlit Insights tab and export summary.json.",
        "io": [
            "Input: ranked dataframe with patent_date/search_text/score.",
            "Output: trend dataframe, terms dataframe, stats dict.",
            "Term extraction uses TF-IDF average weighting with generic-term filtering.",
        ],
        "failures": [
            "Missing date/text/score columns can produce empty outputs; debug by printing available columns.",
            "Top terms can be noisy if max_docs too low/high; debug by tuning k and max_docs.",
            "Year parsing fails on malformed dates; debug by sampling patent_date values.",
        ],
        "interview": [
            "This module turns ranked rows into management-friendly insight summaries.",
            "Business value: trend, term, and score snapshots help prioritize strategy quickly.",
            "It keeps analytics lightweight, fast, and directly tied to current query context.",
        ],
    },
    "src/export.py": {
        "purpose": "Exports reproducible run bundles: ranked CSV, JSON summary, and append-only run log.",
        "pipeline": "Final operational step after analysis; invoked from Streamlit Export tab and CLI flow.",
        "io": [
            "Input: query, ranked dataframe, optional trend and term dataframes.",
            "Output files: ranked_patents.csv, summary.json, run_log.csv.",
            "Return: paths and run_id for UI feedback or automation chaining.",
        ],
        "failures": [
            "Filesystem permission/path issues; debug by checking out_root and writable directories.",
            "Non-serializable values in summary payload; debug by forcing numeric conversion for weights/scores.",
            "Race condition on same-second run_id in concurrent runs; debug by adding milliseconds if needed.",
        ],
        "interview": [
            "This module provides auditability and reproducibility for every search run.",
            "Business value: teams can share and archive exactly what was reviewed and why.",
            "The append-only log supports governance and traceability in IP workflows.",
        ],
    },
    "app.py": {
        "purpose": "Provides an executive-friendly Streamlit interface that orchestrates search, ranking, explainability, enrichment, analytics, and export.",
        "pipeline": "Entry point for end users. Calls every pipeline module in sequence and presents outputs in results/insights/export tabs.",
        "io": [
            "Inputs: user query, fetch limit, display limit, UI button events.",
            "Outputs: interactive table, quick links, charts, metrics, export buttons and files.",
            "Session state stores ranked dataframe, trend, terms, stats, and export paths.",
        ],
        "failures": [
            "Upstream module errors surfaced in UI; debug from st.error messages and traceback in terminal.",
            "Streamlit cache staleness after code changes; debug with Clear cache + rerun.",
            "Large queries can slow ranking/enrichment; debug by reducing n_results/top_k_display.",
        ],
        "interview": [
            "This app converts a technical NLP pipeline into a business-ready decision dashboard.",
            "Business value: non-technical stakeholders can run searches, inspect evidence, and export reports in minutes.",
            "It demonstrates full-stack ownership from data ingestion to executive presentation layer.",
        ],
    },
}

NOTES_ID: dict[str, dict[str, Any]] = {
    "src/api_patents.py": {
        "purpose": "Mengambil data paten dari endpoint ekspor The Lens tanpa token API, lalu menormalkan hasil ke skema dataframe yang konsisten.",
        "pipeline": "Dipanggil di tahap awal oleh Streamlit dan blok uji. Output-nya dipakai oleh preprocess, ranking, explainability, analytics, dan export.",
        "io": [
            "Input: query string dan batas n.",
            "Output kolom: patent_number, patent_title, patent_abstract, patent_date, assignee_organization, company, patent_url, publication_no, doc_type, legal_status, source.",
            "Variabel penting: URL endpoint Lens, daftar field CSV, dan kandidat kolom company/doc/legal.",
        ],
        "failures": [
            "HTTP 4xx/5xx atau respons anti-bot Lens; debug dengan status code dan cuplikan respons.",
            "Content-type bukan CSV atau CSV rusak; debug dengan cek 300 karakter pertama payload.",
            "Kolom publikasi/company tidak muncul; debug dengan mencetak header CSV mentah.",
        ],
        "interview": [
            "Modul ini membuat proses retrieval eksternal menjadi terkontrol dan konsisten.",
            "Nilai bisnisnya: data mentah pihak ketiga langsung diubah ke format siap analisis.",
            "Risiko jaringan dan perubahan skema dipusatkan di satu modul agar maintenance lebih mudah.",
        ],
    },
    "src/preprocess.py": {
        "purpose": "Membersihkan field teks, melengkapi kolom yang hilang, menormalkan search_text, dan menghapus duplikasi sebelum semantic ranking.",
        "pipeline": "Menerima output api_patents lalu mengirim data bersih ke similarity, explain, dan analytics.",
        "io": [
            "Input utama: patent_title, patent_abstract, patent_number, company, patent_url (jika ada).",
            "Output tambahan: search_text serta jaminan kolom metadata penting tetap ada.",
            "Prioritas deduplikasi: patent_number, fallback ke patent_title.",
        ],
        "failures": [
            "Konversi string bisa menutupi masalah tipe data upstream; debug dengan cek dtypes sebelum/sesudah.",
            "Lowercase agresif bisa memengaruhi tampilan judul; debug dengan sampling raw vs cleaned.",
            "Deduplikasi bisa membuang baris yang diharapkan; debug dengan hitung duplicate key.",
        ],
        "interview": [
            "Modul ini menjaga kualitas input sebelum masuk model embedding.",
            "Nilai bisnisnya: noise lebih rendah berarti hasil ranking lebih presisi.",
            "Sekaligus menstabilkan ketersediaan metadata untuk UI dan export.",
        ],
    },
    "src/similarity.py": {
        "purpose": "Menghitung skor kemiripan semantik antara query dan teks paten menggunakan SentenceTransformers dengan kombinasi skor title/full text.",
        "pipeline": "Dipanggil setelah preprocess. Hasil ranking dipakai oleh explainability, enrichment, analytics, dan UI.",
        "io": [
            "Input: query_text dan dataframe dengan patent_title + patent_abstract.",
            "Output: score_title, score_full, score serta urutan data berdasarkan skor.",
            "Mendukung top_k dan text_col untuk fleksibilitas alur.",
        ],
        "failures": [
            "Dependensi sentence-transformers tidak terpasang; debug dengan import test dan install paket.",
            "Loading model pertama lebih lambat; debug dengan perbandingan first run vs second run.",
            "Query kosong memicu ValueError; debug validasi input pada UI.",
        ],
        "interview": [
            "Ini mesin ranking yang mengubah relevansi teks menjadi angka prioritas.",
            "Nilai bisnisnya: analis fokus ke paten paling relevan terlebih dahulu.",
            "Bobot title/full text memberi keseimbangan antara sinyal ringkas dan konteks detail.",
        ],
    },
    "src/explain.py": {
        "purpose": "Membuat alasan ringan berbasis term (why_terms) agar hasil ranking mudah dijelaskan ke pengguna.",
        "pipeline": "Jalan setelah similarity. Kolom why_terms ditampilkan di UI dan masuk ke bundle export.",
        "io": [
            "Input: dataframe hasil ranking, query_text, dan optional text_col.",
            "Output: dataframe dengan kolom why_terms.",
            "Menggunakan TF-IDF pada query + dokumen teratas dengan filter term generik.",
        ],
        "failures": [
            "Vocab TF-IDF kosong jika teks terlalu minim; debug dengan cek sampel corpus top_m.",
            "Term generik masih lolos jika vocab berubah; debug dengan tuning GENERIC_TERMS.",
            "top_m terlalu besar menambah latensi; debug dengan profiling waktu fit vectorizer.",
        ],
        "interview": [
            "Modul ini menambah transparansi: kenapa paten tertentu masuk peringkat atas.",
            "Nilai bisnisnya: mengurangi kesan black-box dan mempercepat validasi pakar.",
            "Penjelasan tetap ringan tanpa menambah kompleksitas model berat.",
        ],
    },
    "src/enrich_lens.py": {
        "purpose": "Memperkaya metadata publikasi/jenis/status yang kosong dengan scraping halaman Lens berbasis regex.",
        "pipeline": "Dipakai setelah explainability (biasanya hanya baris tampilan) agar UI/report lebih lengkap tanpa token API resmi.",
        "io": [
            "Input: dataframe dengan patent_url dan kolom metadata target.",
            "Output: dataframe yang terisi publication_no/doc_type/legal_status jika ditemukan.",
            "Kontrol performa: max_rows dan sleep_sec.",
        ],
        "failures": [
            "Rate limit atau status non-200 dari Lens; debug dengan log URL + status code.",
            "Regex gagal karena perubahan HTML; debug dengan simpan sample page text.",
            "Salah klasifikasi doc_type jika kind code ambigu; debug aturan normalisasi publication_no.",
        ],
        "interview": [
            "Ini layer enrichment pragmatis saat akses API resmi terbatas.",
            "Nilai bisnisnya: metadata keputusan (status/jenis/publikasi) lebih lengkap untuk eksekutif.",
            "Desainnya sengaja ringan dan dibatasi max_rows agar latensi terkontrol.",
        ],
    },
    "src/analytics.py": {
        "purpose": "Membuat insight ringan: tren tahun, top terms, dan statistik skor dari hasil ranking.",
        "pipeline": "Berjalan setelah ranking/explain dan dipakai oleh tab Insights serta summary export.",
        "io": [
            "Input: dataframe ranking dengan patent_date/search_text/score.",
            "Output: trend dataframe, terms dataframe, dan stats dict.",
            "Ekstraksi term memakai rata-rata TF-IDF dengan filter term generik.",
        ],
        "failures": [
            "Kolom tanggal/teks/skor hilang menghasilkan output kosong; debug dengan cek daftar kolom.",
            "Top terms bisa noisy jika max_docs tidak tepat; debug dengan tuning k dan max_docs.",
            "Parsing tahun gagal pada format tanggal buruk; debug dengan sampling patent_date.",
        ],
        "interview": [
            "Modul ini mengubah hasil ranking menjadi insight yang mudah dibaca manajemen.",
            "Nilai bisnisnya: tren, term, dan skor membantu prioritisasi strategi cepat.",
            "Analitik tetap ringan, cepat, dan relevan dengan query aktif.",
        ],
    },
    "src/export.py": {
        "purpose": "Mengekspor bundle run yang reproducible: CSV ranking, JSON summary, dan log audit append-only.",
        "pipeline": "Tahap operasional akhir setelah analisis; dipanggil dari tab Export dan alur CLI.",
        "io": [
            "Input: query, ranked_df, serta optional trend_df dan terms_df.",
            "Output file: ranked_patents.csv, summary.json, run_log.csv.",
            "Return: path-path penting dan run_id untuk feedback UI/otomasi.",
        ],
        "failures": [
            "Masalah permission/path filesystem; debug dengan cek out_root dan hak tulis.",
            "Nilai non-serializable di payload summary; debug dengan konversi numeric eksplisit.",
            "Bentrok run_id pada eksekusi bersamaan; debug dengan menambah resolusi timestamp.",
        ],
        "interview": [
            "Modul ini memastikan setiap run bisa diaudit dan direproduksi.",
            "Nilai bisnisnya: hasil screening bisa dibagikan dan diarsipkan dengan jejak jelas.",
            "Run log append-only mendukung governance dan traceability proses IP.",
        ],
    },
    "app.py": {
        "purpose": "Menyediakan UI Streamlit yang ramah eksekutif untuk mengorkestrasi seluruh pipeline dari query sampai export.",
        "pipeline": "Entry point pengguna non-teknis. Memanggil semua modul pipeline dan menampilkan hasil di tab Results/Insights/Export.",
        "io": [
            "Input: query pengguna, batas fetch, batas tampilan, dan event tombol UI.",
            "Output: tabel interaktif, quick links, chart, KPI, serta file export.",
            "Session state menyimpan ranked dataframe, trend, terms, stats, dan path export.",
        ],
        "failures": [
            "Error modul upstream muncul di UI; debug dari pesan st.error dan traceback terminal.",
            "Cache Streamlit stale setelah perubahan kode; debug dengan Clear cache + rerun.",
            "Query besar membuat ranking/enrichment lambat; debug dengan menurunkan n_results/top_k_display.",
        ],
        "interview": [
            "Aplikasi ini mengubah pipeline NLP teknis menjadi dashboard keputusan yang mudah dipakai.",
            "Nilai bisnisnya: stakeholder non-teknis bisa melakukan screening dan export laporan dalam hitungan menit.",
            "Menunjukkan end-to-end ownership: retrieval data, ranking, explainability, analytics, sampai presentasi eksekutif.",
        ],
    },
}


def parse_functions(source: str) -> list[dict[str, str]]:
    tree = ast.parse(source)
    funcs: list[dict[str, str]] = []
    for node in tree.body:
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue

        params = []
        for arg in node.args.args:
            if arg.arg == "self":
                continue
            if arg.annotation is not None:
                try:
                    annotation = ast.unparse(arg.annotation)
                    params.append(f"{arg.arg}: {annotation}")
                except Exception:
                    params.append(arg.arg)
            else:
                params.append(arg.arg)

        returns = "None"
        if node.returns is not None:
            try:
                returns = ast.unparse(node.returns)
            except Exception:
                returns = "Any"

        doc = ast.get_docstring(node) or ""
        doc = doc.strip().split(".")[0].strip()

        funcs.append(
            {
                "name": node.name,
                "params": ", ".join(params),
                "returns": returns,
                "behavior": doc or "No docstring; behavior inferred from code flow.",
            }
        )
    return funcs


def detect_constants(source: str) -> list[str]:
    tree = ast.parse(source)
    names: list[str] = []
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id.isupper():
                    names.append(target.id)
    return names


def short_snippet(source: str, max_lines: int = 12) -> str:
    lines = [line.rstrip() for line in source.splitlines() if line.strip()]
    return "\n".join(lines[:max_lines])


def add_bullets(doc: Document, items: list[str]) -> None:
    for item in items:
        doc.add_paragraph(item, style="List Bullet")


def build_doc(lang: str, output_path: Path) -> None:
    notes = NOTES_EN if lang == "en" else NOTES_ID
    sec = SECTION_TITLES[lang]

    doc = Document()
    if lang == "en":
        doc.add_heading("Patent Prior Screening - Code Explanation", level=0)
        doc.add_paragraph(
            "This document explains each Python file module-by-module and block-by-block."
        )
    else:
        doc.add_heading("Patent Prior Screening - Penjelasan Kode", level=0)
        doc.add_paragraph(
            "Dokumen ini menjelaskan setiap file Python per modul dan per blok kode."
        )

    doc.add_heading("Overall Architecture", level=1)
    doc.add_paragraph(ARCHITECTURE_FLOW)

    for rel_path in TARGET_FILES:
        path = PROJECT_ROOT / rel_path
        source = path.read_text(encoding="utf-8-sig")
        funcs = parse_functions(source)
        constants = detect_constants(source)
        snippet = short_snippet(source, max_lines=12)
        note = notes[rel_path]

        doc.add_page_break()
        doc.add_heading(rel_path, level=1)

        doc.add_heading(sec["purpose"], level=2)
        doc.add_paragraph(note["purpose"])

        doc.add_heading(sec["pipeline"], level=2)
        doc.add_paragraph(note["pipeline"])

        doc.add_heading(sec["io"], level=2)
        add_bullets(doc, note["io"])

        doc.add_heading(sec["functions"], level=2)
        if not funcs:
            if lang == "en":
                doc.add_paragraph("No callable function definitions were detected.")
            else:
                doc.add_paragraph("Tidak ditemukan definisi fungsi yang bisa dipanggil.")
        else:
            for f in funcs:
                if lang == "en":
                    text = (
                        f"{f['name']}({f['params']}) -> {f['returns']}\n"
                        f"Behavior: {f['behavior']}"
                    )
                else:
                    text = (
                        f"{f['name']}({f['params']}) -> {f['returns']}\n"
                        f"Perilaku: {f['behavior']}"
                    )
                doc.add_paragraph(text, style="List Bullet")

        doc.add_heading(sec["blocks"], level=2)
        if lang == "en":
            block_items = [
                "Imports: external dependencies and standard-library utilities required by the module.",
                "Constants: "
                + (", ".join(constants) if constants else "no uppercase constants declared."),
                "Core logic: public functions orchestrate retrieval/cleaning/scoring/explanation/enrichment based on module role.",
                "Error handling: explicit validation, try/except, and safe fallbacks prevent pipeline crashes.",
                "__main__ test: quick manual smoke path for standalone verification.",
            ]
            doc.add_paragraph("Short code snippet (context only):")
        else:
            block_items = [
                "Imports: dependensi eksternal dan utilitas standard library yang dibutuhkan modul.",
                "Constants: "
                + (", ".join(constants) if constants else "tidak ada konstanta uppercase."),
                "Core logic: fungsi publik mengorkestrasi retrieval/cleaning/scoring/explain/enrich sesuai peran modul.",
                "Error handling: validasi eksplisit, try/except, dan fallback aman agar pipeline tidak mudah crash.",
                "__main__ test: jalur smoke test cepat untuk verifikasi manual.",
            ]
            doc.add_paragraph("Cuplikan kode singkat (hanya konteks):")
        add_bullets(doc, block_items)
        doc.add_paragraph(snippet, style="Intense Quote")

        doc.add_heading(sec["failures"], level=2)
        add_bullets(doc, note["failures"])

        doc.add_heading(sec["interview"], level=2)
        add_bullets(doc, note["interview"])

    output_path.parent.mkdir(parents=True, exist_ok=True)
    doc.save(output_path)


def main() -> None:
    out_en = PROJECT_ROOT / "code_explanation_en.docx"
    out_id = PROJECT_ROOT / "code_explanation_id.docx"

    build_doc("en", out_en)
    build_doc("id", out_id)

    print(f"Created: {out_en}")
    print(f"Created: {out_id}")


if __name__ == "__main__":
    main()
