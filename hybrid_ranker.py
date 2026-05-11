import json
import numpy as np
# pyrefly: ignore [missing-import]
from rank_bm25 import BM25Okapi
from semantic_search import semantic_search, load_faiss_index, encode_query, load_embeddings

DOCS_PATH = "data/documents.json"
PROCESSED_DOCS_PATH = "data/processed_docs.json"
TOP_K = 5

_bm25 = None
_tokenized_corpus = None
_docs = None


def load_documents():
    global _docs
    if _docs is None:
        with open(DOCS_PATH, "r", encoding="utf-8") as f:
            _docs = json.load(f)
    return _docs


def load_processed_docs():
    with open(PROCESSED_DOCS_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


def get_bm25():
    global _bm25, _tokenized_corpus
    if _bm25 is None:
        processed = load_processed_docs()
        _tokenized_corpus = [doc["tokens"] for doc in processed]
        _bm25 = BM25Okapi(_tokenized_corpus)
    return _bm25


def bm25_search(query, top_k=TOP_K):
    bm25 = get_bm25()
    query_tokens = query.lower().split()
    scores = bm25.get_scores(query_tokens)

    top_indices = np.argsort(scores)[::-1][:top_k]
    results = [(int(idx), float(scores[idx])) for idx in top_indices if scores[idx] > 0]

    return results


def normalize_scores(scores):
    if not scores:
        return {}

    values = [s for _, s in scores]
    min_val = min(values)
    max_val = max(values)
    range_val = max_val - min_val

    if range_val == 0:
        return {doc_id: 1.0 for doc_id, _ in scores}

    return {doc_id: (score - min_val) / range_val for doc_id, score in scores}


def hybrid_search(query, top_k=TOP_K, alpha=0.6, bm25_results=None, semantic_results=None):
    if bm25_results is None:
        bm25_results = bm25_search(query, top_k=top_k * 3)

    if semantic_results is None:
        semantic_results = semantic_search(query, top_k=top_k * 3)

    bm25_norm = normalize_scores(bm25_results)
    semantic_norm = normalize_scores(semantic_results)

    all_doc_ids = set(bm25_norm.keys()) | set(semantic_norm.keys())

    hybrid_scores = {}
    for doc_id in all_doc_ids:
        bm25_score = bm25_norm.get(doc_id, 0.0)
        sem_score = semantic_norm.get(doc_id, 0.0)
        hybrid_scores[doc_id] = alpha * bm25_score + (1 - alpha) * sem_score

    ranked = sorted(hybrid_scores.items(), key=lambda x: x[1], reverse=True)
    return ranked[:top_k]


def run_hybrid_ranker():
    print("=" * 60)
    print("HYBRID RANKING MODULE")
    print("=" * 60)

    docs = load_documents()

    test_queries = [
        "artificial intelligence",
        "machine learning algorithms",
        "deep learning neural networks",
        "information retrieval search",
    ]

    for q in test_queries:
        print(f"\nQuery: {q}")

        bm25_res = bm25_search(q, top_k=5)
        print(f"\n  BM25 Results:")
        for doc_id, score in bm25_res:
            print(f"    [{doc_id}] {docs[doc_id]['title']} (score: {score:.4f})")

        sem_res = semantic_search(q, top_k=5)
        print(f"\n  Semantic Results:")
        for doc_id, score in sem_res:
            print(f"    [{doc_id}] {docs[doc_id]['title']} (score: {score:.4f})")

        hybrid_res = hybrid_search(q, top_k=5, alpha=0.6)
        print(f"\n  Hybrid Results (alpha=0.6):")
        for doc_id, score in hybrid_res:
            print(f"    [{doc_id}] {docs[doc_id]['title']} (score: {score:.4f})")


if __name__ == "__main__":
    run_hybrid_ranker()
