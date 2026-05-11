# TolerantSpider 🕸️🔍

## 💡 The Project Idea
In real-world text retrieval, user queries are rarely perfect. They are often filled with typographical errors, phonetic misspellings, and inexact phrasing. Standard exact-match indexing fails completely under these conditions. 

**TolerantSpider** is a custom, from-scratch Information Retrieval (IR) pipeline built to tackle the "vocabulary mismatch" problem. It combines classical NLP heuristics with modern semantic search to build an advanced intelligent search engine that understands meaning, retrieves efficiently, ranks accurately, and optimizes for speed.

## ⚙️ Architecture & Pipeline Description

### Part 1: Core IR Pipeline

#### 1. Ingestion & Preprocessing 📥
* **Web Scraping (`scraper.py`):** Targets Wikipedia articles on AI topics, extracts clean text via BFS crawling.
* **Text Normalization (`preprocessing.py`):** Applies tokenization, stopword removal, and lemmatization.

#### 2. Multi-Strategy Indexing 🗂️
* **Positional Inverted Index (`indexer.py`):** Maps every token to its exact document and character position.
* **Weighted Index / TF-IDF (`indexer.py`):** Calculates Term Frequency-Inverse Document Frequency for ranking.

#### 3. Phonetic Tolerance Algorithms 🗣️
* **Soundex & Metaphone Hashing (`phonetic.py`):** Maps similar-sounding words to identical keys.

#### 4. Tolerant Query Execution 🎯
* **Query Correction (`corrector.py` & `search.py`):** Intercepts misspelled queries, maps to closest vocabulary terms.
* **Evaluation (`evaluator.py`):** Basic Precision@K, Recall, MAP, MRR evaluation.

---

### Part 2: Advanced IR Extensions

#### 5. Semantic Search 🧠 (`semantic_search.py`)
* Uses `all-MiniLM-L6-v2` sentence transformer model
* Converts documents and queries into dense vector embeddings
* Uses FAISS (Facebook AI Similarity Search) for fast vector similarity search
* Returns top-k most semantically relevant documents

#### 6. Query Expansion 🔄 (`query_expansion.py`)
* **WordNet Expansion:** Adds synonyms from WordNet synsets
* **Embedding Expansion:** Finds semantically similar vocabulary terms using embeddings
* **Combined Mode:** Merges both approaches for maximum recall

#### 7. Hybrid Ranking ⚖️ (`hybrid_ranker.py`)
* BM25 scoring via `rank_bm25` library
* Combines BM25 with semantic similarity scores
* Formula: `Final Score = α × BM25_normalized + (1-α) × Semantic_Similarity`
* Configurable alpha weight (default: 0.6)

#### 8. Advanced Evaluation 📊 (`advanced_evaluator.py`)
* Metrics: Precision, Recall, F1-Score, MAP, NDCG
* Evaluates all 4 system configurations:
  - Baseline TF-IDF
  - Baseline + Query Expansion
  - Semantic Search
  - Hybrid Ranking (BM25 + Semantic)

#### 9. Ablation Study 🔬 (`ablation_study.py`)
* Runs all configurations through evaluation
* Generates comparison tables (printed + CSV)
* Creates bar charts for each metric
* Provides improvement analysis vs baseline

#### 10. Efficiency Optimization ⚡ (`efficiency.py`)
* **Query Caching:** LRU cache for repeated queries
* **Posting List Compression:** Variable-byte (VByte) encoding
* **Skip Pointers:** Fast posting list intersection
* **FAISS ANN Search:** Optimized vector similarity search
* **Benchmarks:** Timing comparison of all retrieval methods

## 🚀 Setup & Usage

```bash
# 1. Clone the repository
git clone https://github.com/yourusername/TolerantSpider.git
cd TolerantSpider

# 2. Install dependencies
pip install -r requirements.txt

# 3. Run the full base pipeline (Scrape -> Preprocess -> Index -> Phonetic)
python main.py --all

# 4. Build semantic embeddings and FAISS index
python main.py --build-embeddings

# 5. Interactive search modes
python main.py --search              # Basic search
python main.py --advanced-search     # Advanced search (semantic/hybrid/bm25/expanded)

# 6. Run advanced evaluation
python main.py --evaluate

# 7. Run ablation study (generates tables + charts)
python main.py --ablation

# 8. Run efficiency benchmarks
python main.py --benchmark

# 9. Run individual modules
python semantic_search.py
python query_expansion.py
python hybrid_ranker.py
python advanced_evaluator.py
python ablation_study.py
python efficiency.py
```

## 📁 Project Structure

```
TolerantSpider/
├── main.py                  # Orchestrator with CLI interface
├── scraper.py               # Step 1: Web scraping
├── preprocessing.py         # Step 2: Text preprocessing
├── indexer.py               # Step 3: Index construction
├── phonetic.py              # Step 4: Phonetic matching
├── corrector.py             # Step 5: Query correction
├── search.py                # Step 6: Search engine (baseline)
├── evaluator.py             # Step 7: Basic evaluation
├── test_queries.py          # Step 8: Testing
├── semantic_search.py       # Step 9: Semantic search + FAISS
├── query_expansion.py       # Step 10: Query expansion
├── hybrid_ranker.py         # Step 11: BM25 + semantic hybrid ranking
├── advanced_evaluator.py    # Step 12: Advanced evaluation (F1, MAP, NDCG)
├── ablation_study.py        # Step 13: Ablation study + charts
├── efficiency.py            # Step 14: Efficiency benchmarks
├── requirements.txt         # Dependencies
├── data/                    # Data files
│   ├── documents.json
│   ├── processed_docs.json
│   ├── positional_index.json
│   ├── tfidf_index.json
│   ├── doc_norms.json
│   ├── soundex_index.json
│   ├── metaphone_index.json
│   ├── doc_embeddings.npy       # (generated)
│   └── faiss_index.bin          # (generated)
└── results/                 # (generated) Charts and CSV
    ├── ablation_results.csv
    ├── precision_comparison.png
    ├── recall_comparison.png
    ├── f1_comparison.png
    ├── map_comparison.png
    ├── ndcg_comparison.png
    ├── ablation_combined.png
    └── timing_comparison.png
```

## 📦 Tech Stack

| Library | Purpose |
|---------|---------|
| `requests` + `beautifulsoup4` | Web scraping |
| `nltk` | Tokenization, stopwords, lemmatization, WordNet |
| `sentence-transformers` | Semantic embeddings (all-MiniLM-L6-v2) |
| `faiss-cpu` | Fast vector similarity search |
| `rank-bm25` | BM25 scoring |
| `scikit-learn` | ML utilities |
| `numpy` | Numerical computation |
| `pandas` | Data manipulation |
| `matplotlib` | Chart generation |
