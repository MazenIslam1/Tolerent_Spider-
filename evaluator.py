"""
evaluator.py - Step 8 (Advanced): IR Evaluation
==============================================
Metrics:
    - Precision@k
    - Recall
    - MAP (Mean Average Precision)
    - MRR (Mean Reciprocal Rank)

Design:
    - Clean modular evaluation
    - Easy to extend
"""

import json
from statistics import mean

from search import search

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

DOCS_PATH = "data/documents.json"
TOP_K = 5

# ---------------------------------------------------------------------------
# Ground Truth (Relevance Judgments)
# ---------------------------------------------------------------------------

GROUND_TRUTH = {
    "artificial intelligence": [0, 1, 2],
    "machine learning": [1, 3, 4],
    "deep learning": [4, 5],
    "information retrieval": [6, 7],
}

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def extract_doc_ids(results):
    """
    Normalize results:
    [(doc_id, score), ...] OR [doc_id,...] → [doc_id,...]
    """
    ids = []
    for r in results:
        if isinstance(r, tuple):
            ids.append(r[0])
        else:
            ids.append(r)
    return ids


# ---------------------------------------------------------------------------
# Precision@K
# ---------------------------------------------------------------------------

def precision_at_k(results, relevant, k):
    results = results[:k]
    hits = sum(1 for r in results if r in relevant)
    return hits / k


# ---------------------------------------------------------------------------
# Recall
# ---------------------------------------------------------------------------

def recall(results, relevant):
    if not relevant:
        return 0.0
    hits = sum(1 for r in results if r in relevant)
    return hits / len(relevant)


# ---------------------------------------------------------------------------
# Average Precision (AP)
# ---------------------------------------------------------------------------

def average_precision(results, relevant):
    """
    AP = average of precision@k for each relevant hit
    """
    hits = 0
    precisions = []

    for i, doc_id in enumerate(results, start=1):
        if doc_id in relevant:
            hits += 1
            precisions.append(hits / i)

    if not precisions:
        return 0.0

    return sum(precisions) / len(relevant)


# ---------------------------------------------------------------------------
# Mean Average Precision (MAP)
# ---------------------------------------------------------------------------

def mean_average_precision(all_results, ground_truth):
    aps = []

    for query, results in all_results.items():
        relevant = ground_truth.get(query, [])
        ap = average_precision(results, relevant)
        aps.append(ap)

    return mean(aps) if aps else 0.0


# ---------------------------------------------------------------------------
# MRR (Mean Reciprocal Rank)
# ---------------------------------------------------------------------------

def reciprocal_rank(results, relevant):
    """
    1 / rank of first relevant doc
    """
    for i, doc_id in enumerate(results, start=1):
        if doc_id in relevant:
            return 1 / i
    return 0.0


def mean_reciprocal_rank(all_results, ground_truth):
    rrs = []

    for query, results in all_results.items():
        relevant = ground_truth.get(query, [])
        rr = reciprocal_rank(results, relevant)
        rrs.append(rr)

    return mean(rrs) if rrs else 0.0


# ---------------------------------------------------------------------------
# Evaluation Runner
# ---------------------------------------------------------------------------

def evaluate():
    print("=" * 60)
    print("IR EVALUATION REPORT")
    print("=" * 60)

    all_results = {}

    precisions = []
    recalls = []

    print("\n--- Per Query Evaluation ---")

    for query, relevant in GROUND_TRUTH.items():

        raw_results = search(query)
        results = extract_doc_ids(raw_results)

        all_results[query] = results

        p = precision_at_k(results, relevant, TOP_K)
        r = recall(results, relevant)

        precisions.append(p)
        recalls.append(r)

        print(f"\nQuery: {query}")
        print(f"Relevant: {relevant}")
        print(f"Retrieved: {results}")
        print(f"P@{TOP_K}: {p:.3f}")
        print(f"Recall: {r:.3f}")

    # Global metrics
    map_score = mean_average_precision(all_results, GROUND_TRUTH)
    mrr_score = mean_reciprocal_rank(all_results, GROUND_TRUTH)

    print("\n--- Overall Metrics ---")
    print(f"Avg Precision@{TOP_K}: {mean(precisions):.3f}")
    print(f"Avg Recall          : {mean(recalls):.3f}")
    print(f"MAP                 : {map_score:.3f}")
    print(f"MRR                 : {mrr_score:.3f}")

    return {
        "precision": mean(precisions),
        "recall": mean(recalls),
        "MAP": map_score,
        "MRR": mrr_score
    }


# ---------------------------------------------------------------------------
# Entry Point
# ---------------------------------------------------------------------------

def run_evaluator():
    return evaluate()


if __name__ == "__main__":
    run_evaluator()