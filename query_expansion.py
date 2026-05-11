import json
import numpy as np
import nltk
from nltk.corpus import wordnet
from sentence_transformers import SentenceTransformer
from preprocessing import preprocess_text

VOCAB_PATH = "data/positional_index.json"
MODEL_NAME = "all-MiniLM-L6-v2"

_model = None
_vocab = None
_vocab_embeddings = None


def get_model():
    global _model
    if _model is None:
        _model = SentenceTransformer(MODEL_NAME)
    return _model


def load_vocab():
    global _vocab
    if _vocab is None:
        with open(VOCAB_PATH, "r", encoding="utf-8") as f:
            _vocab = list(json.load(f).keys())
    return _vocab


def get_vocab_embeddings():
    global _vocab_embeddings
    if _vocab_embeddings is None:
        model = get_model()
        vocab = load_vocab()
        _vocab_embeddings = model.encode(vocab, show_progress_bar=False, normalize_embeddings=True)
        _vocab_embeddings = np.array(_vocab_embeddings, dtype="float32")
    return _vocab_embeddings


def wordnet_expand(query):
    nltk.download("wordnet", quiet=True)
    nltk.download("omw-1.4", quiet=True)

    tokens = query.lower().split()
    expanded = set(tokens)

    for token in tokens:
        synsets = wordnet.synsets(token)
        for syn in synsets[:3]:
            for lemma in syn.lemmas():
                name = lemma.name().replace("_", " ").lower()
                expanded.add(name)

    return list(expanded)


def embedding_expand(query, top_n=5):
    model = get_model()
    vocab = load_vocab()
    vocab_emb = get_vocab_embeddings()

    q_emb = model.encode([query], normalize_embeddings=True)
    q_emb = np.array(q_emb, dtype="float32")

    similarities = np.dot(vocab_emb, q_emb.T).flatten()
    top_indices = np.argsort(similarities)[::-1][:top_n]

    tokens = query.lower().split()
    expanded = set(tokens)

    for idx in top_indices:
        expanded.add(vocab[idx])

    return list(expanded)


def expand_query(query, method="both", top_n=5):
    if method == "wordnet":
        expanded_terms = wordnet_expand(query)
    elif method == "embedding":
        expanded_terms = embedding_expand(query, top_n=top_n)
    elif method == "both":
        wn_terms = wordnet_expand(query)
        emb_terms = embedding_expand(query, top_n=top_n)
        expanded_terms = list(set(wn_terms + emb_terms))
    else:
        expanded_terms = query.lower().split()

    return " ".join(expanded_terms)


def run_query_expansion():
    print("=" * 60)
    print("QUERY EXPANSION MODULE")
    print("=" * 60)

    test_queries = [
        "AI jobs",
        "deep learning",
        "search engine",
        "robot vision",
    ]

    for q in test_queries:
        print(f"\nOriginal Query: {q}")

        wn_expanded = expand_query(q, method="wordnet")
        print(f"WordNet Expanded: {wn_expanded}")

        emb_expanded = expand_query(q, method="embedding")
        print(f"Embedding Expanded: {emb_expanded}")

        both_expanded = expand_query(q, method="both")
        print(f"Combined Expanded: {both_expanded}")


if __name__ == "__main__":
    run_query_expansion()
