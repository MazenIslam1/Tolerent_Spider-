import argparse

from scraper import run_scraper
from preprocessing import run_preprocessing
from indexer import run_indexer
from phonetic import run_phonetic
from search import search, display_results

import json

DOCS_PATH = "data/documents.json"


def run_full_pipeline():
    print("\n[*] Running FULL PIPELINE...\n")

    docs = run_scraper()
    processed = run_preprocessing()
    pos, tfidf, norms = run_indexer()
    sx, mp = run_phonetic()

    print("\n[OK] Pipeline Completed Successfully!\n")


def build_embeddings():
    from semantic_search import build_document_embeddings, build_faiss_index

    print("\n[*] Building Semantic Embeddings...\n")

    embeddings = build_document_embeddings()
    index = build_faiss_index(embeddings)

    print("\n[OK] Embeddings and FAISS Index Built!\n")


def interactive_search():
    print("\n[>] Interactive Search Mode (type 'exit' to quit)\n")

    with open(DOCS_PATH, "r", encoding="utf-8") as f:
        docs = json.load(f)

    while True:
        query = input("\nEnter query: ")

        if query.lower() in ["exit", "quit"]:
            print("Exiting search...")
            break

        results = search(query)
        display_results(results, docs)


def advanced_interactive_search():
    from semantic_search import semantic_search
    from hybrid_ranker import hybrid_search, bm25_search
    from query_expansion import expand_query

    print("\n[>] Advanced Search Mode (type 'exit' to quit)")
    print("  Modes: baseline | semantic | bm25 | hybrid | expanded\n")

    with open(DOCS_PATH, "r", encoding="utf-8") as f:
        docs = json.load(f)

    while True:
        query = input("\nEnter query: ")
        if query.lower() in ["exit", "quit"]:
            print("Exiting search...")
            break

        mode = input("Mode [hybrid]: ").strip().lower() or "hybrid"

        if mode == "baseline":
            results = search(query)
        elif mode == "semantic":
            results = semantic_search(query, top_k=5)
        elif mode == "bm25":
            results = bm25_search(query, top_k=5)
        elif mode == "hybrid":
            results = hybrid_search(query, top_k=5, alpha=0.6)
        elif mode == "expanded":
            expanded = expand_query(query, method="both")
            print(f"Expanded Query: {expanded}")
            results = search(expanded)
        else:
            print("Unknown mode. Using hybrid.")
            results = hybrid_search(query, top_k=5, alpha=0.6)

        display_results(results, docs)


def run_evaluation():
    from advanced_evaluator import run_full_evaluation
    run_full_evaluation()


def run_ablation():
    from ablation_study import run_ablation_study
    run_ablation_study()


def run_benchmarks():
    from efficiency import run_efficiency_benchmarks
    run_efficiency_benchmarks()


def run_step(step):
    if step == "scrape":
        run_scraper()
    elif step == "preprocess":
        run_preprocessing()
    elif step == "index":
        run_indexer()
    elif step == "phonetic":
        run_phonetic()
    else:
        print("[ERROR] Unknown step")


def main():
    parser = argparse.ArgumentParser(
        description="TolerantSpider - Advanced IR Search Engine"
    )

    parser.add_argument("--all", action="store_true", help="Run full pipeline")
    parser.add_argument("--step", type=str, help="Run specific step: scrape | preprocess | index | phonetic")
    parser.add_argument("--search", action="store_true", help="Run interactive search (baseline)")
    parser.add_argument("--build-embeddings", action="store_true", help="Build semantic embeddings and FAISS index")
    parser.add_argument("--advanced-search", action="store_true", help="Run advanced interactive search")
    parser.add_argument("--evaluate", action="store_true", help="Run advanced evaluation")
    parser.add_argument("--ablation", action="store_true", help="Run ablation study")
    parser.add_argument("--benchmark", action="store_true", help="Run efficiency benchmarks")

    args = parser.parse_args()

    if args.all:
        run_full_pipeline()

    elif args.step:
        run_step(args.step)

    elif args.search:
        interactive_search()

    elif args.build_embeddings:
        build_embeddings()

    elif args.advanced_search:
        advanced_interactive_search()

    elif args.evaluate:
        run_evaluation()

    elif args.ablation:
        run_ablation()

    elif args.benchmark:
        run_benchmarks()

    else:
        print("\n[!] No option provided. Use --help\n")


if __name__ == "__main__":
    main()