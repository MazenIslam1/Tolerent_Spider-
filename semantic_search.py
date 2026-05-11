import os
import json
import numpy as np
from sentence_transformers import SentenceTransformer
try:
    # pyrefly: ignore [missing-import]
    import faiss
except ImportError:
    raise ImportError("faiss-cpu is required. Install with: pip install faiss-cpu")

DOCS_PATH = "data/documents.json"
EMBEDDINGS_PATH = "data/doc_embeddings.npy"
FAISS_INDEX_PATH = "data/faiss_index.bin"
MODEL_NAME = "all-MiniLM-L6-v2"
TOP_K = 5

_model = None


def get_model():
    global _model
    if _model is None:
        _model = SentenceTransformer(MODEL_NAME)
    return _model


def load_documents():
    with open(DOCS_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


def build_document_embeddings(docs=None):
    if docs is None:
        docs = load_documents()

    model = get_model()
    texts = [d["title"] + " " + d["content"] for d in docs]
    embeddings = model.encode(texts, show_progress_bar=True, normalize_embeddings=True)
    embeddings = np.array(embeddings, dtype="float32")

    os.makedirs(os.path.dirname(EMBEDDINGS_PATH) or ".", exist_ok=True)
    np.save(EMBEDDINGS_PATH, embeddings)
    print(f"Saved document embeddings -> {EMBEDDINGS_PATH} (shape: {embeddings.shape})")

    return embeddings


def build_faiss_index(embeddings=None):
    if embeddings is None:
        embeddings = load_embeddings()

    dim = embeddings.shape[1]
    index = faiss.IndexFlatIP(dim)
    index.add(embeddings)

    os.makedirs(os.path.dirname(FAISS_INDEX_PATH) or ".", exist_ok=True)
    faiss.write_index(index, FAISS_INDEX_PATH)
    print(f"Saved FAISS index -> {FAISS_INDEX_PATH} ({index.ntotal} vectors)")

    return index


def load_embeddings():
    return np.load(EMBEDDINGS_PATH)


def load_faiss_index():
    return faiss.read_index(FAISS_INDEX_PATH)


def encode_query(query):
    model = get_model()
    q_emb = model.encode([query], normalize_embeddings=True)
    return np.array(q_emb, dtype="float32")


def semantic_search(query, top_k=TOP_K, index=None):
    if index is None:
        index = load_faiss_index()

    q_emb = encode_query(query)
    scores, indices = index.search(q_emb, top_k)

    results = []
    for i in range(len(indices[0])):
        doc_id = int(indices[0][i])
        score = float(scores[0][i])
        if doc_id >= 0:
            results.append((doc_id, score))

    return results


def semantic_search_bruteforce(query, top_k=TOP_K, embeddings=None):
    if embeddings is None:
        embeddings = load_embeddings()

    q_emb = encode_query(query)
    similarities = np.dot(embeddings, q_emb.T).flatten()

    top_indices = np.argsort(similarities)[::-1][:top_k]
    results = [(int(idx), float(similarities[idx])) for idx in top_indices]

    return results


def run_semantic_search():
    print("=" * 60)
    print("SEMANTIC SEARCH MODULE")
    print("=" * 60)

    docs = load_documents()

    if not os.path.exists(EMBEDDINGS_PATH):
        embeddings = build_document_embeddings(docs)
    else:
        embeddings = load_embeddings()
        print(f"Loaded existing embeddings: {embeddings.shape}")

    if not os.path.exists(FAISS_INDEX_PATH):
        index = build_faiss_index(embeddings)
    else:
        index = load_faiss_index()
        print(f"Loaded existing FAISS index: {index.ntotal} vectors")

    test_queries = [
        "artificial intelligence",
        "machine learning algorithms",
        "deep neural networks",
        "search engine information retrieval",
    ]

    for q in test_queries:
        results = semantic_search(q, top_k=5, index=index)
        print(f"\nQuery: {q}")
        for doc_id, score in results:
            print(f"  [{doc_id}] {docs[doc_id]['title']} (score: {score:.4f})")

    return embeddings, index


if __name__ == "__main__":
    run_semantic_search()
