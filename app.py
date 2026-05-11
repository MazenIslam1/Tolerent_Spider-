import streamlit as st
import json
import os
import subprocess
import sys
from PIL import Image

try:
    from search import search as baseline_search, correct_query, load_json
    from semantic_search import semantic_search
    from hybrid_ranker import hybrid_search, bm25_search
    from query_expansion import expand_query
    from corrector import get_correction_candidates   # NEW
except ImportError:
    st.error("Make sure you are running this file from inside the main TolerantSpider folder.")

st.set_page_config(page_title="TolerantSpider UI", page_icon="🕷️", layout="wide")

# ---------------------------------------------------------------------------
# Session state initialisation  (must run before any widget)
# ---------------------------------------------------------------------------
if "search_triggered"  not in st.session_state:
    st.session_state.search_triggered  = False
if "candidates_map"    not in st.session_state:
    st.session_state.candidates_map    = {}
if "last_query"        not in st.session_state:
    st.session_state.last_query        = ""
if "last_mode"         not in st.session_state:
    st.session_state.last_mode         = ""
if "search_results"    not in st.session_state:
    st.session_state.search_results    = []
if "final_query"       not in st.session_state:
    st.session_state.final_query       = ""

# ---------------------------------------------------------------------------
# Data loaders
# ---------------------------------------------------------------------------
@st.cache_data
def load_docs():
    if os.path.exists("data/documents.json"):
        with open("data/documents.json", "r", encoding="utf-8") as f:
            return json.load(f)
    return []

@st.cache_data
def load_correction_data():
    if os.path.exists("data/positional_index.json"):
        try:
            vocab  = set(load_json("data/positional_index.json").keys())
            sx_idx = load_json("data/soundex_index.json")
            mp_idx = load_json("data/metaphone_index.json")
            return vocab, sx_idx, mp_idx
        except Exception:
            pass
    return set(), {}, {}

docs = load_docs()
vocab, sx_idx, mp_idx = load_correction_data()

def get_doc_by_id(doc_id):
    for d in docs:
        if d["id"] == doc_id:
            return d
    return None

def run_search(final_query, mode):
    """Run the chosen search mode and return results."""
    if mode == "Baseline TF-IDF":
        return baseline_search(final_query)
    elif mode == "Semantic Search":
        return semantic_search(final_query, top_k=5)
    elif mode == "BM25 Only":
        return bm25_search(final_query, top_k=5)
    elif mode == "Hybrid (BM25 + Semantic)":
        return hybrid_search(final_query, top_k=5, alpha=0.6)
    elif mode == "Query Expansion":
        expanded = expand_query(final_query, method="both")
        st.info(f"**Query expanded to:** {expanded}")
        return baseline_search(expanded)
    return []

# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------
st.sidebar.title("🕷️ TolerantSpider")
st.sidebar.markdown("Smart and Tolerant Search Engine")

menu = st.sidebar.radio("Select Screen:", [
    "🔍 Search Engine",
    "⚙️ Data Management (Pipeline)",
    "📊 Evaluation and Analysis",
    "⏱️ Efficiency Benchmarks"
])

# ===========================================================================
# 🔍 SEARCH ENGINE
# ===========================================================================
if menu == "🔍 Search Engine":
    st.title("🔍 Smart Search Engine")

    col1, col2 = st.columns([3, 1])
    with col1:
        query = st.text_input(
            "Type your search query here...",
            placeholder="Example: machin learnin"
        )
    with col2:
        mode = st.selectbox("Search Mode:", [
            "Hybrid (BM25 + Semantic)",
            "Semantic Search",
            "Baseline TF-IDF",
            "Query Expansion"
        ])

    # ── STEP 1 : user clicks Search ────────────────────────────────────────
    if st.button("Search 🚀") and query:
        # Reset previous state whenever a new search is launched
        st.session_state.search_triggered = True
        st.session_state.last_query       = query
        st.session_state.last_mode        = mode
        st.session_state.search_results   = []
        st.session_state.final_query      = query

        # Build candidates map  (Jaccard + edit distance ≤ 2)
        if vocab and sx_idx and mp_idx:
            try:
                st.session_state.candidates_map = get_correction_candidates(
                    query, vocab, sx_idx, mp_idx
                )
            except Exception as e:
                st.session_state.candidates_map = {}
                st.warning(f"Correction step skipped: {e}")
        else:
            st.session_state.candidates_map = {}

        # If there are NO misspelled tokens → run search immediately
        has_corrections = any(
            not (len(opts) == 1 and opts[0] == tok)
            for tok, opts in st.session_state.candidates_map.items()
        )
        if not has_corrections:
            with st.spinner("Searching..."):
                st.session_state.search_results = run_search(query, mode)
            st.session_state.final_query = query

    # ── STEP 2 : show radio choices if there are misspelled tokens ─────────
    if st.session_state.search_triggered and st.session_state.candidates_map:

        has_corrections = any(
            not (len(opts) == 1 and opts[0] == tok)
            for tok, opts in st.session_state.candidates_map.items()
        )

        if has_corrections:
            st.markdown("---")
            st.subheader("🔤 Spelling Correction — Pick your intended words:")
            st.caption(
                "Candidates are ranked by **Edit Distance** (lower = better) "
                "and **Jaccard Similarity** (higher = better). "
                "Select a correction and results update automatically."
            )

            # Import scoring helpers for display
            from corrector import edit_distance, jaccard_similarity

            corrected_tokens = []
            for token, options in st.session_state.candidates_map.items():
                if len(options) == 1 and options[0] == token:
                    # Token is already correct — no choice needed
                    corrected_tokens.append(token)
                else:
                    # Build labels that show edit-distance & Jaccard scores
                    option_labels = []
                    for opt in options:
                        ed  = edit_distance(token, opt)
                        jac = jaccard_similarity(token, opt)
                        option_labels.append(
                            f"{opt}  (edit dist = {ed}, jaccard = {jac:.2f})"
                        )

                    chosen_label = st.radio(
                        f"Instead of **'{token}'**, did you mean:",
                        option_labels,
                        index=0,          # best candidate pre-selected
                        key=f"choice_{token}"
                    )
                    # Extract the actual word (everything before the first two spaces)
                    chosen_word = chosen_label.split("  (")[0]
                    corrected_tokens.append(chosen_word)

            final_query = " ".join(corrected_tokens)
            st.session_state.final_query = final_query

            st.info(f"🔎 Searching for: **{final_query}**")

            # ── Auto-search with the selected corrections ──────────────────
            with st.spinner("Searching with corrected query..."):
                st.session_state.search_results = run_search(
                    final_query, st.session_state.last_mode
                )

    # ── STEP 3 : display results ───────────────────────────────────────────
    if st.session_state.search_results:
        st.markdown("---")
        st.success(f"Results found for: **{st.session_state.final_query}**")

        for r in st.session_state.search_results:
            doc_id   = r[0] if isinstance(r, tuple) else r
            score    = r[1] if isinstance(r, tuple) else None
            doc_data = get_doc_by_id(doc_id)
            if doc_data:
                with st.expander(
                    f"📄 {doc_data['title']} (ID: {doc_id})"
                    f" — Score: {round(score, 4) if score else 'N/A'}"
                ):
                    st.write(doc_data["content"][:500] + "...")
                    st.caption(f"[Wikipedia Link]({doc_data['url']})")

    elif st.session_state.search_triggered and not st.session_state.search_results:
        no_corrections = not any(
            not (len(opts) == 1 and opts[0] == tok)
            for tok, opts in st.session_state.candidates_map.items()
        )
        if no_corrections:
            st.warning("No results found.")

# ===========================================================================
# ⚙️ DATA MANAGEMENT
# ===========================================================================
elif menu == "⚙️ Data Management (Pipeline)":
    st.title("⚙️ Update and Build Database")
    st.info("From here you can run any step in the pipeline to scrape new data or build indexes.")

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("1. Build Classic Data")

        if st.button("🕸️ Run Scraper"):
            from scraper import run_scraper
            with st.spinner("Scraping articles..."):
                run_scraper()
            st.success("Articles scraped successfully!")

        if st.button("🧹 Run Preprocessing"):
            from preprocessing import run_preprocessing
            with st.spinner("Cleaning data..."):
                run_preprocessing()
            st.success("Data cleaned successfully!")

        if st.button("🗂️ Run Indexer"):
            from indexer import run_indexer
            with st.spinner("Building TF-IDF indexes..."):
                run_indexer()
            st.success("Indexing completed successfully!")

        if st.button("🔊 Run Phonetic"):
            from phonetic import run_phonetic
            with st.spinner("Building phonetic indexes..."):
                run_phonetic()
            st.success("Phonetic indexes built successfully!")

    with col2:
        st.subheader("2. Build Artificial Intelligence")

        if st.button("🧠 Build Embeddings & FAISS Index"):
            from semantic_search import build_document_embeddings, build_faiss_index
            with st.spinner("Converting articles to embeddings and building FAISS..."):
                embeddings = build_document_embeddings()
                build_faiss_index(embeddings)
            st.success("Embeddings built and ready for semantic search!")

# ===========================================================================
# 📊 EVALUATION AND ANALYSIS
# ===========================================================================
elif menu == "📊 Evaluation and Analysis":
    st.title("📊 Evaluation and Ablation Study Dashboard")

    if st.button("Run Evaluation Now"):
        from advanced_evaluator import run_full_evaluation
        with st.spinner("Running evaluation, please wait..."):
            metrics = run_full_evaluation()
        st.success("Evaluation completed!")
        st.dataframe(metrics)

    st.markdown("---")
    st.subheader("📈 Ablation Study Charts")
    st.caption("These charts demonstrate the superiority of the Hybrid and Semantic systems.")

    results_dir = "results"
    if os.path.exists(results_dir):
        images = [
            f for f in os.listdir(results_dir)
            if "timing"    not in f.lower()
            and "benchmark" not in f.lower()
            and f.endswith(".png")
        ]
        if images:
            cols = st.columns(2)
            for i, img_name in enumerate(images):
                img_path = os.path.join(results_dir, img_name)
                image    = Image.open(img_path)
                cols[i % 2].image(image, caption=img_name, use_column_width=True)
        else:
            st.info("No ablation charts found. Run the Ablation command from the terminal to generate them.")

# ===========================================================================
# ⏱️ EFFICIENCY BENCHMARKS
# ===========================================================================
elif menu == "⏱️ Efficiency Benchmarks":
    st.title("⏱️ Efficiency Benchmarks")
    st.info("Run this test to measure the speed and performance of the different search algorithms.")

    if st.button("Run Benchmarks 🚀"):
        with st.spinner("Running benchmarks, this might take a few seconds..."):
            try:
                if not os.path.exists("results"):
                    os.makedirs("results")

                result = subprocess.run(
                    [sys.executable, "main.py", "--benchmark"],
                    capture_output=True, text=True
                )
                st.success("Benchmarks completed!")
                if result.stdout:
                    st.text_area("Benchmark Results (Output):", result.stdout, height=400)
                if result.stderr:
                    st.error(f"Errors (if any):\n{result.stderr}")
            except Exception as e:
                st.error(f"Failed to run benchmarks: {e}")

    results_dir = "results"
    if os.path.exists(results_dir):
        images = [
            f for f in os.listdir(results_dir)
            if ("timing" in f.lower() or "benchmark" in f.lower())
            and f.endswith(".png")
        ]
        if images:
            st.markdown("---")
            st.subheader("📈 Benchmark Charts")
            cols = st.columns(2)
            for i, img_name in enumerate(images):
                img_path = os.path.join(results_dir, img_name)
                image    = Image.open(img_path)
                cols[i % 2].image(image, caption=img_name, use_column_width=True)