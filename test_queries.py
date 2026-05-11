"""
test_queries.py - Step 8: Testing & Evaluation
=============================================
Evaluate:
    - Query correction
    - Search quality
    - Precision@k
    - Recall (approx)

Uses:
    search.py as backend
"""

import json

from collections import defaultdict

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

DOCS_PATH = "data/documents.json"
TOP_K = 5

# ---------------------------------------------------------------------------
# Import Search Engine
# ---------------------------------------------------------------------------

from search import search


# ---------------------------------------------------------------------------
# Load Documents
# ---------------------------------------------------------------------------

def load_docs(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


# ---------------------------------------------------------------------------
# Ground Truth (Manual Relevance Judgments)
# ---------------------------------------------------------------------------

"""
IMPORTANT:
This is a SMALL evaluation set (like real IR prototyping).

We define:
query → relevant doc_ids

In real systems:
- This is created by human annotators
- Much larger dataset
"""

GROUND_TRUTH = {
    "artificial intelligence": [0, 1, 2],
    "machine learning": [1, 3, 4],
    "deep learning": [4, 5],
    "information retrieval": [6, 7],
}


# ---------------------------------------------------------------------------
# Precision@K
# ---------------------------------------------------------------------------

def precision_at_k(results, relevant, k):
    """
    Precision@k = (# relevant in top k) / k
    """
    results_k = results[:k]

    hits = 0
    for r in results_k:
        doc_id = r[0] if isinstance(r, tuple) else r
        if doc_id in relevant:
            hits += 1

    return hits / k


# ---------------------------------------------------------------------------
# Recall
# ---------------------------------------------------------------------------

def recall(results, relevant):
    """
    Recall = (# relevant retrieved) / (total relevant)
    """
    retrieved = set()

    for r in results:
        doc_id = r[0] if isinstance(r, tuple) else r
        retrieved.add(doc_id)

    relevant = set(relevant)

    hits = len(retrieved & relevant)

    return hits / len(relevant) if relevant else 0


# ---------------------------------------------------------------------------
# Evaluation Runner
# ---------------------------------------------------------------------------

def evaluate():
    print("=" * 60)
    print("STEP 8 - Testing & Evaluation")
    print("=" * 60)

    docs = load_docs(DOCS_PATH)

    all_precisions = []
    all_recalls = []

    print("\n--- Evaluation Results ---")

    for query, relevant_docs in GROUND_TRUTH.items():

        print(f"\nQuery: {query}")

        results = search(query)

        p = precision_at_k(results, relevant_docs, TOP_K)
        r = recall(results, relevant_docs)

        all_precisions.append(p)
        all_recalls.append(r)

        print(f"Relevant Docs : {relevant_docs}")
        print(f"Results       : {[r[0] if isinstance(r, tuple) else r for r in results]}")
        print(f"Precision@{TOP_K}: {p:.2f}")
        print(f"Recall        : {r:.2f}")

    # Overall metrics
    avg_p = sum(all_precisions) / len(all_precisions)
    avg_r = sum(all_recalls) / len(all_recalls)

    print("\n--- Overall Metrics ---")
    print(f"Average Precision@{TOP_K}: {avg_p:.2f}")
    print(f"Average Recall         : {avg_r:.2f}")


# ---------------------------------------------------------------------------
# Extra Tests (Error Handling)
# ---------------------------------------------------------------------------

def test_wrong_queries():
    print("\n--- Wrong Query Tests ---")

    wrong_queries = [
        "artifical inteligence",
        "machin learnng",
        "retrival system",
    ]

    for q in wrong_queries:
        print(f"\nQuery: {q}")
        results = search(q)
        print(f"Results: {results}")


# ---------------------------------------------------------------------------
# Entry Point
# ---------------------------------------------------------------------------

def run_tests():
    evaluate()
    test_wrong_queries()


if __name__ == "__main__":
    run_tests()