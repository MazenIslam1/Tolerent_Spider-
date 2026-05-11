"""
indexer.py - Step 3: Inverted Index Construction
================================================
Input   : data/processed_docs.json
Output  : 
    - data/positional_index.json
    - data/tfidf_index.json
    - data/doc_norms.json

Build:
    1) Positional Inverted Index
    2) TF-IDF Weighted Index

"""

import os
import json
import math
from collections import defaultdict

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

INPUT_PATH = "data/processed_docs.json"

POS_INDEX_PATH   = "data/positional_index.json"
TFIDF_INDEX_PATH = "data/tfidf_index.json"
DOC_NORMS_PATH   = "data/doc_norms.json"


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------

def load_processed_docs(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


# ---------------------------------------------------------------------------
# Positional Inverted Index
# ---------------------------------------------------------------------------

def build_positional_index(docs):
    """
    term → doc_id → [positions]

    Positions = index of token in document
    """
    index = defaultdict(lambda: defaultdict(list))

    for doc in docs:
        doc_id = doc["id"]
        tokens = doc["tokens"]

        for position, term in enumerate(tokens):
            index[term][doc_id].append(position)

    return index


# ---------------------------------------------------------------------------
# TF-IDF Index
# ---------------------------------------------------------------------------

def compute_idf(docs):
    """
    IDF = log(N / df)
    """
    N = len(docs)
    df = defaultdict(int)

    for doc in docs:
        for term in set(doc["tokens"]):
            df[term] += 1

    idf = {}
    for term, freq in df.items():
        idf[term] = math.log(N / (freq + 1)) + 1  # smoothing

    return idf


def build_tfidf_index(docs, idf):
    """
    term → doc_id → tf-idf weight
    """
    index = defaultdict(dict)

    for doc in docs:
        doc_id = doc["id"]
        tf = doc["tf"]

        for term, freq in tf.items():
            weight = freq * idf.get(term, 0.0)
            index[term][doc_id] = weight

    return index


# ---------------------------------------------------------------------------
# Document Norms (for cosine similarity)
# ---------------------------------------------------------------------------

def compute_doc_norms(tfidf_index):
    """
    norm(doc) = sqrt(sum(weights^2))
    """
    norms = defaultdict(float)

    for term, postings in tfidf_index.items():
        for doc_id, weight in postings.items():
            norms[doc_id] += weight ** 2

    for doc_id in norms:
        norms[doc_id] = math.sqrt(norms[doc_id])

    return norms


# ---------------------------------------------------------------------------
# Persistence
# ---------------------------------------------------------------------------

def save_json(data, path):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)

    # Convert defaultdict → dict
    def convert(obj):
        if isinstance(obj, defaultdict):
            obj = {k: convert(v) for k, v in obj.items()}
        elif isinstance(obj, dict):
            obj = {k: convert(v) for k, v in obj.items()}
        return obj

    data = convert(data)

    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False)

    print(f"Saved -> {path}")


# ---------------------------------------------------------------------------
# Debug / Inspection
# ---------------------------------------------------------------------------

def show_sample(pos_index, tfidf_index):
    """
    Show sample entries for understanding
    """
    print("\n--- Sample Positional Index ---")
    for i, (term, postings) in enumerate(pos_index.items()):
        print(f"{term} -> {dict(list(postings.items())[:2])}")
        if i == 3:
            break

    print("\n--- Sample TF-IDF Index ---")
    for i, (term, postings) in enumerate(tfidf_index.items()):
        print(f"{term} -> {dict(list(postings.items())[:2])}")
        if i == 3:
            break


def corpus_stats(docs, pos_index):
    vocab_size = len(pos_index)
    print("\n--- Index Statistics ---")
    print(f"Total docs      : {len(docs)}")
    print(f"Vocabulary size : {vocab_size}")


# ---------------------------------------------------------------------------
# Entry Point
# ---------------------------------------------------------------------------

def run_indexer():
    print("=" * 60)
    print("STEP 3 - Index Construction")
    print("=" * 60)

    docs = load_processed_docs(INPUT_PATH)

    # 1) Positional Index
    pos_index = build_positional_index(docs)

    # 2) TF-IDF
    idf = compute_idf(docs)
    tfidf_index = build_tfidf_index(docs, idf)

    # 3) Norms
    doc_norms = compute_doc_norms(tfidf_index)

    # Save
    save_json(pos_index, POS_INDEX_PATH)
    save_json(tfidf_index, TFIDF_INDEX_PATH)
    save_json(doc_norms, DOC_NORMS_PATH)

    # Debug
    show_sample(pos_index, tfidf_index)
    corpus_stats(docs, pos_index)

    return pos_index, tfidf_index, doc_norms


if __name__ == "__main__":
    run_indexer()