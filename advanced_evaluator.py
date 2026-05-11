import json
import numpy as np
from statistics import mean

from search import search as baseline_search
from semantic_search import semantic_search, load_faiss_index
from query_expansion import expand_query
from hybrid_ranker import hybrid_search, bm25_search

DOCS_PATH = "data/documents.json"
TOP_K = 5

# تم تحديث نموذج الإجابة ليتناسب مع الـ 50 مقال الجديد
GROUND_TRUTH = {
    "artificial intelligence": [0, 1, 2, 23, 31, 45, 47, 48],
    "machine learning": [1, 3, 4, 12, 37, 39, 40],
    "deep learning": [3, 4, 31, 39],
    "information retrieval": [5, 6, 24],
    "neural network": [3, 4, 39],
    "natural language processing": [2, 25, 26, 31, 44],
    "computer vision": [8, 15, 35],
    "robotics": [9, 27],
}


def extract_doc_ids(results):
    ids = []
    for r in results:
        if isinstance(r, tuple):
            ids.append(r[0])
        else:
            ids.append(r)
    return ids


def precision_at_k(retrieved, relevant, k):
    retrieved_k = retrieved[:k]
    hits = sum(1 for r in retrieved_k if r in relevant)
    return hits / k if k > 0 else 0.0


def recall_at_k(retrieved, relevant, k=None):
    if k:
        retrieved = retrieved[:k]
    if not relevant:
        return 0.0
    hits = sum(1 for r in retrieved if r in relevant)
    return hits / len(relevant)


def f1_score(precision, recall):
    if precision + recall == 0:
        return 0.0
    return 2 * (precision * recall) / (precision + recall)


def average_precision(retrieved, relevant):
    hits = 0
    precisions = []
    for i, doc_id in enumerate(retrieved, start=1):
        if doc_id in relevant:
            hits += 1
            precisions.append(hits / i)
    if not precisions:
        return 0.0
    return sum(precisions) / len(relevant)


def dcg_at_k(retrieved, relevant, k):
    dcg = 0.0
    for i, doc_id in enumerate(retrieved[:k]):
        rel = 1.0 if doc_id in relevant else 0.0
        dcg += rel / np.log2(i + 2)
    return dcg


def ndcg_at_k(retrieved, relevant, k):
    dcg = dcg_at_k(retrieved, relevant, k)
    ideal = sorted([1.0 if doc_id in relevant else 0.0 for doc_id in retrieved[:k]], reverse=True)
    ideal_relevant = min(len(relevant), k)
    idcg = sum(1.0 / np.log2(i + 2) for i in range(ideal_relevant))
    if idcg == 0:
        return 0.0
    return dcg / idcg


def search_with_expansion(query, top_k=TOP_K):
    expanded = expand_query(query, method="both")
    return baseline_search(expanded)


def search_semantic(query, top_k=TOP_K):
    return semantic_search(query, top_k=top_k)


def search_hybrid(query, top_k=TOP_K):
    return hybrid_search(query, top_k=top_k, alpha=0.6)


def evaluate_system(search_fn, system_name, ground_truth=None):
    if ground_truth is None:
        ground_truth = GROUND_TRUTH

    print(f"\n{'='*60}")
    print(f"EVALUATING: {system_name}")
    print(f"{'='*60}")

    all_precisions = []
    all_recalls = []
    all_f1s = []
    all_aps = []
    all_ndcgs = []

    all_results = {}

    for query, relevant in ground_truth.items():
        raw_results = search_fn(query)
        retrieved = extract_doc_ids(raw_results)
        all_results[query] = retrieved

        p = precision_at_k(retrieved, relevant, TOP_K)
        r = recall_at_k(retrieved, relevant, TOP_K)
        f1 = f1_score(p, r)
        ap = average_precision(retrieved, relevant)
        ndcg = ndcg_at_k(retrieved, relevant, TOP_K)

        all_precisions.append(p)
        all_recalls.append(r)
        all_f1s.append(f1)
        all_aps.append(ap)
        all_ndcgs.append(ndcg)

        print(f"\n  Query: {query}")
        print(f"  Relevant: {relevant}")
        print(f"  Retrieved: {retrieved}")
        print(f"  P@{TOP_K}: {p:.3f} | Recall: {r:.3f} | F1: {f1:.3f} | AP: {ap:.3f} | NDCG: {ndcg:.3f}")

    metrics = {
        "system": system_name,
        "precision": mean(all_precisions),
        "recall": mean(all_recalls),
        "f1": mean(all_f1s),
        "map": mean(all_aps),
        "ndcg": mean(all_ndcgs),
    }

    print(f"\n  --- {system_name} Overall ---")
    print(f"  Avg Precision@{TOP_K}: {metrics['precision']:.3f}")
    print(f"  Avg Recall:           {metrics['recall']:.3f}")
    print(f"  Avg F1-Score:         {metrics['f1']:.3f}")
    print(f"  MAP:                  {metrics['map']:.3f}")
    print(f"  NDCG@{TOP_K}:            {metrics['ndcg']:.3f}")

    return metrics


def run_full_evaluation():
    print("=" * 60)
    print("ADVANCED IR EVALUATION")
    print("=" * 60)

    systems = [
        (baseline_search, "Baseline TF-IDF"),
        (search_with_expansion, "Baseline + Query Expansion"),
        (search_semantic, "Semantic Search"),
        (search_hybrid, "Hybrid Ranking (BM25 + Semantic)"),
    ]

    all_metrics = []
    for search_fn, name in systems:
        metrics = evaluate_system(search_fn, name)
        all_metrics.append(metrics)

    print(f"\n\n{'='*80}")
    print("SUMMARY COMPARISON TABLE")
    print(f"{'='*80}")
    print(f"{'System':<35} {'Precision':>10} {'Recall':>10} {'F1':>10} {'MAP':>10} {'NDCG':>10}")
    print("-" * 85)
    for m in all_metrics:
        print(f"{m['system']:<35} {m['precision']:>10.3f} {m['recall']:>10.3f} {m['f1']:>10.3f} {m['map']:>10.3f} {m['ndcg']:>10.3f}")

    return all_metrics


if __name__ == "__main__":
    run_full_evaluation()