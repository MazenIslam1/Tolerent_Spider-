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
except ImportError:
    st.error("Make sure you are running this file from inside the main TolerantSpider folder.")

st.set_page_config(page_title="TolerantSpider UI", page_icon="🕷️", layout="wide")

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
            vocab = set(load_json("data/positional_index.json").keys())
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

st.sidebar.title("🕷️ TolerantSpider")
st.sidebar.markdown("Smart and Tolerant Search Engine")
menu = st.sidebar.radio("Select Screen:", [
    "🔍 Search Engine", 
    "⚙️ Data Management (Pipeline)", 
    "📊 Evaluation and Analysis",
    "⏱️ Efficiency Benchmarks"
])

if menu == "🔍 Search Engine":
    st.title("🔍 Smart Search Engine")
    
    col1, col2 = st.columns([3, 1])
    with col1:
        query = st.text_input("Type your search query here...", placeholder="Example: machin learnin")
    with col2:
        mode = st.selectbox("Search Mode:", ["Hybrid (BM25 + Semantic)", "Semantic Search", "BM25 Only", "Baseline TF-IDF", "Query Expansion"])

    if st.button("Search 🚀") and query:
        st.markdown("---")
        
        if vocab and sx_idx and mp_idx:
            try:
                corrected_tokens = correct_query(query, vocab, sx_idx, mp_idx)
                corrected_query_str = " ".join(corrected_tokens)
                
                if corrected_query_str.lower() != query.lower():
                    st.info(f"💡 Did you mean: **{corrected_query_str}** ?")
            except Exception:
                pass

        results = []
        
        with st.spinner("Searching..."):
            if mode == "Baseline TF-IDF":
                results = baseline_search(query)
            elif mode == "Semantic Search":
                results = semantic_search(query, top_k=5)
            elif mode == "BM25 Only":
                results = bm25_search(query, top_k=5)
            elif mode == "Hybrid (BM25 + Semantic)":
                results = hybrid_search(query, top_k=5, alpha=0.6)
            elif mode == "Query Expansion":
                expanded = expand_query(query, method="both")
                st.info(f"**Query expanded to:** {expanded}")
                results = baseline_search(expanded)

        if results:
            st.success("Results found!")
            for r in results:
                doc_id = r[0] if isinstance(r, tuple) else r
                score = r[1] if isinstance(r, tuple) else None
                
                doc_data = get_doc_by_id(doc_id)
                if doc_data:
                    with st.expander(f"📄 {doc_data['title']} (ID: {doc_id}) - Score: {score if score else 'N/A'}"):
                        st.write(doc_data['content'][:500] + "...")
                        st.caption(f"[Wikipedia Link]({doc_data['url']})")
        else:
            st.warning("No results found.")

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
        # الفلتر ده هيستبعد أي صورة فيها كلمة benchmark أو timing من شاشة التقييم
        images = [f for f in os.listdir(results_dir) if "timing" not in f.lower() and "benchmark" not in f.lower() and f.endswith(".png")]
        if images:
            cols = st.columns(2)
            for i, img_name in enumerate(images):
                img_path = os.path.join(results_dir, img_name)
                image = Image.open(img_path)
                cols[i % 2].image(image, caption=img_name, use_column_width=True)
        else:
            st.info("No ablation charts found. Run the Ablation command from the terminal to generate them.")

elif menu == "⏱️ Efficiency Benchmarks":
    st.title("⏱️ Efficiency Benchmarks")
    st.info("Run this test to measure the speed and performance of the different search algorithms (e.g., FAISS vs Brute-force).")
    
    if st.button("Run Benchmarks 🚀"):
        with st.spinner("Running benchmarks, this might take a few seconds..."):
            try:
                if not os.path.exists("results"):
                    os.makedirs("results")
                    
                result = subprocess.run([sys.executable, "main.py", "--benchmark"], capture_output=True, text=True)
                st.success("Benchmarks completed!")
                
                if result.stdout:
                    st.text_area("Benchmark Results (Output):", result.stdout, height=400)
                
                if result.stderr:
                    st.error(f"Errors (if any):\n{result.stderr}")
                            
            except Exception as e:
                st.error(f"Failed to run benchmarks: {e}")
                
    # الجزء ده هيعرض صورة المقارنة دايماً في الشاشة دي لوحدها
    results_dir = "results"
    if os.path.exists(results_dir):
        # الفلتر ده هيجيب أي صورة فيها كلمة benchmark أو timing
        images = [f for f in os.listdir(results_dir) if ("timing" in f.lower() or "benchmark" in f.lower()) and f.endswith(".png")]
        if images:
            st.markdown("---")
            st.subheader("📈 Benchmark Charts")
            cols = st.columns(2)
            for i, img_name in enumerate(images):
                img_path = os.path.join(results_dir, img_name)
                image = Image.open(img_path)
                cols[i % 2].image(image, caption=img_name, use_column_width=True)