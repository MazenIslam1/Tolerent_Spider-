import os
import json
import time
import struct
import numpy as np
from functools import lru_cache
from collections import OrderedDict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

DOCS_PATH = "data/documents.json"
POS_INDEX_PATH = "data/positional_index.json"
RESULTS_DIR = "results"


def ensure_results_dir():
    os.makedirs(RESULTS_DIR, exist_ok=True)


class QueryCache:
    def __init__(self, max_size=100):
        self.cache = OrderedDict()
        self.max_size = max_size
        self.hits = 0
        self.misses = 0

    def get(self, query):
        if query in self.cache:
            self.hits += 1
            self.cache.move_to_end(query)
            return self.cache[query]
        self.misses += 1
        return None

    def put(self, query, result):
        if query in self.cache:
            self.cache.move_to_end(query)
        else:
            if len(self.cache) >= self.max_size:
                self.cache.popitem(last=False)
        self.cache[query] = result

    def stats(self):
        total = self.hits + self.misses
        hit_rate = self.hits / total if total > 0 else 0
        return {
            "hits": self.hits,
            "misses": self.misses,
            "total": total,
            "hit_rate": hit_rate,
        }


def vbyte_encode(number):
    bytes_list = []
    while number >= 128:
        bytes_list.append(number & 0x7F)
        number >>= 7
    bytes_list.append(number | 0x80)
    return bytes(bytes_list)


def vbyte_decode(byte_stream):
    numbers = []
    current = 0
    shift = 0
    for b in byte_stream:
        if b & 0x80:
            current |= (b & 0x7F) << shift
            numbers.append(current)
            current = 0
            shift = 0
        else:
            current |= (b & 0x7F) << shift
            shift += 7
    return numbers


def compress_posting_list(doc_ids):
    sorted_ids = sorted(doc_ids)
    gaps = [sorted_ids[0]]
    for i in range(1, len(sorted_ids)):
        gaps.append(sorted_ids[i] - sorted_ids[i - 1])

    encoded = b""
    for gap in gaps:
        encoded += vbyte_encode(gap)

    return encoded


def decompress_posting_list(compressed):
    gaps = vbyte_decode(compressed)
    if not gaps:
        return []

    doc_ids = [gaps[0]]
    for i in range(1, len(gaps)):
        doc_ids.append(doc_ids[-1] + gaps[i])

    return doc_ids


class SkipPointerList:
    def __init__(self, posting_list):
        self.postings = sorted(posting_list)
        self.skip_interval = max(1, int(np.sqrt(len(self.postings))))
        self.skip_pointers = {}
        for i in range(0, len(self.postings), self.skip_interval):
            if i + self.skip_interval < len(self.postings):
                self.skip_pointers[i] = i + self.skip_interval

    def intersect(self, other):
        result = []
        i, j = 0, 0
        p1, p2 = self.postings, other.postings

        while i < len(p1) and j < len(p2):
            if p1[i] == p2[j]:
                result.append(p1[i])
                i += 1
                j += 1
            elif p1[i] < p2[j]:
                if i in self.skip_pointers:
                    skip_to = self.skip_pointers[i]
                    if skip_to < len(p1) and p1[skip_to] <= p2[j]:
                        i = skip_to
                        continue
                i += 1
            else:
                if j in other.skip_pointers:
                    skip_to = other.skip_pointers[j]
                    if skip_to < len(p2) and p2[skip_to] <= p1[i]:
                        j = skip_to
                        continue
                j += 1

        return result


def intersect_naive(list1, list2):
    result = []
    i, j = 0, 0
    while i < len(list1) and j < len(list2):
        if list1[i] == list2[j]:
            result.append(list1[i])
            i += 1
            j += 1
        elif list1[i] < list2[j]:
            i += 1
        else:
            j += 1
    return result


def benchmark_query_caching():
    print("\n" + "=" * 60)
    print("BENCHMARK: Query Caching")
    print("=" * 60)

    from search import search

    cache = QueryCache(max_size=50)
    queries = [
        "artificial intelligence",
        "machine learning",
        "deep learning",
        "neural network",
        "artificial intelligence",
        "machine learning",
        "information retrieval",
        "artificial intelligence",
        "deep learning",
        "computer vision",
        "artificial intelligence",
        "machine learning",
    ]

    uncached_times = []
    for q in queries:
        start = time.perf_counter()
        search(q)
        uncached_times.append(time.perf_counter() - start)
    uncached_total = sum(uncached_times)

    cached_times = []
    for q in queries:
        start = time.perf_counter()
        result = cache.get(q)
        if result is None:
            result = search(q)
            cache.put(q, result)
        cached_times.append(time.perf_counter() - start)
    cached_total = sum(cached_times)

    stats = cache.stats()
    speedup = uncached_total / cached_total if cached_total > 0 else 0

    print(f"  Queries executed: {len(queries)}")
    print(f"  Cache hits: {stats['hits']} | Cache misses: {stats['misses']}")
    print(f"  Hit rate: {stats['hit_rate']:.2%}")
    print(f"  Without caching: {uncached_total*1000:.2f} ms")
    print(f"  With caching:    {cached_total*1000:.2f} ms")
    print(f"  Speedup:         {speedup:.2f}x")

    return {
        "method": "Query Caching",
        "without_opt": uncached_total * 1000,
        "with_opt": cached_total * 1000,
        "speedup": speedup,
    }


def benchmark_posting_compression():
    print("\n" + "=" * 60)
    print("BENCHMARK: Posting List Compression")
    print("=" * 60)

    with open(POS_INDEX_PATH, "r", encoding="utf-8") as f:
        pos_index = json.load(f)

    total_uncompressed = 0
    total_compressed = 0
    terms_tested = 0

    for term, postings in list(pos_index.items())[:100]:
        doc_ids = [int(d) for d in postings.keys()]
        if not doc_ids:
            continue

        uncompressed_size = len(doc_ids) * 4
        compressed = compress_posting_list(doc_ids)
        compressed_size = len(compressed)

        decompressed = decompress_posting_list(compressed)
        assert sorted(doc_ids) == decompressed, f"Compression error for term '{term}'"

        total_uncompressed += uncompressed_size
        total_compressed += compressed_size
        terms_tested += 1

    ratio = total_compressed / total_uncompressed if total_uncompressed > 0 else 1.0

    print(f"  Terms tested: {terms_tested}")
    print(f"  Uncompressed size: {total_uncompressed:,} bytes")
    print(f"  Compressed size:   {total_compressed:,} bytes")
    print(f"  Compression ratio: {ratio:.2%}")
    print(f"  Space saved:       {(1-ratio)*100:.1f}%")

    return {
        "method": "Posting Compression (VByte)",
        "uncompressed_bytes": total_uncompressed,
        "compressed_bytes": total_compressed,
        "ratio": ratio,
    }


def benchmark_skip_pointers():
    print("\n" + "=" * 60)
    print("BENCHMARK: Skip Pointers for Intersection")
    print("=" * 60)

    sizes = [1000, 5000, 10000, 50000]
    results = []

    for size in sizes:
        list1 = sorted(np.random.choice(size * 2, size, replace=False).tolist())
        list2 = sorted(np.random.choice(size * 2, size, replace=False).tolist())

        start = time.perf_counter()
        for _ in range(100):
            intersect_naive(list1, list2)
        naive_time = (time.perf_counter() - start) / 100

        sp1 = SkipPointerList(list1)
        sp2 = SkipPointerList(list2)

        start = time.perf_counter()
        for _ in range(100):
            sp1.intersect(sp2)
        skip_time = (time.perf_counter() - start) / 100

        speedup = naive_time / skip_time if skip_time > 0 else 0

        print(f"  Size={size:>6}: Naive={naive_time*1000:.3f}ms | Skip={skip_time*1000:.3f}ms | Speedup={speedup:.2f}x")
        results.append({
            "size": size,
            "naive_ms": naive_time * 1000,
            "skip_ms": skip_time * 1000,
            "speedup": speedup,
        })

    return results


def benchmark_faiss_vs_bruteforce():
    print("\n" + "=" * 60)
    print("BENCHMARK: FAISS vs Brute-Force Similarity Search")
    print("=" * 60)

    try:
        from semantic_search import (
            semantic_search, semantic_search_bruteforce,
            load_faiss_index, load_embeddings
        )

        index = load_faiss_index()
        embeddings = load_embeddings()

        queries = [
            "artificial intelligence",
            "machine learning",
            "deep learning",
            "information retrieval",
            "computer vision",
        ]

        start = time.perf_counter()
        for q in queries:
            for _ in range(10):
                semantic_search_bruteforce(q, top_k=5, embeddings=embeddings)
        bf_time = (time.perf_counter() - start) / (len(queries) * 10)

        start = time.perf_counter()
        for q in queries:
            for _ in range(10):
                semantic_search(q, top_k=5, index=index)
        faiss_time = (time.perf_counter() - start) / (len(queries) * 10)

        speedup = bf_time / faiss_time if faiss_time > 0 else 0

        print(f"  Brute-force avg: {bf_time*1000:.3f} ms per query")
        print(f"  FAISS avg:       {faiss_time*1000:.3f} ms per query")
        print(f"  Speedup:         {speedup:.2f}x")

        return {
            "method": "FAISS vs Brute-Force",
            "bruteforce_ms": bf_time * 1000,
            "faiss_ms": faiss_time * 1000,
            "speedup": speedup,
        }
    except Exception as e:
        print(f"  Skipped (embeddings not built yet): {e}")
        return None


def benchmark_retrieval_methods():
    print("\n" + "=" * 60)
    print("BENCHMARK: All Retrieval Methods Timing")
    print("=" * 60)

    from search import search as baseline_search
    from hybrid_ranker import bm25_search, hybrid_search

    queries = [
        "artificial intelligence",
        "machine learning",
        "deep learning",
        "information retrieval",
    ]

    methods = {
        "Baseline TF-IDF": baseline_search,
        "BM25": bm25_search,
    }

    try:
        from semantic_search import semantic_search
        methods["Semantic Search"] = semantic_search
        methods["Hybrid (BM25+Semantic)"] = hybrid_search
    except Exception:
        pass

    timing_results = {}

    for name, fn in methods.items():
        start = time.perf_counter()
        for q in queries:
            fn(q)
        total = time.perf_counter() - start
        avg = total / len(queries)
        timing_results[name] = avg * 1000
        print(f"  {name:<30}: {avg*1000:.2f} ms/query")

    return timing_results


def plot_timing_comparison(timing_results):
    ensure_results_dir()

    fig, ax = plt.subplots(figsize=(10, 6))

    names = list(timing_results.keys())
    times = list(timing_results.values())
    colors = ["#2196F3", "#4CAF50", "#FF9800", "#E91E63"][:len(names)]

    bars = ax.barh(names, times, color=colors, edgecolor="white", linewidth=1.5)

    for bar, val in zip(bars, times):
        ax.text(bar.get_width() + max(times) * 0.02, bar.get_y() + bar.get_height() / 2,
                f"{val:.2f} ms", va="center", fontweight="bold", fontsize=11)

    ax.set_title("Retrieval Method Timing Comparison", fontsize=16, fontweight="bold", pad=15)
    ax.set_xlabel("Average Time per Query (ms)", fontsize=12)
    ax.set_xlim(0, max(times) * 1.3)
    ax.grid(axis="x", alpha=0.3, linestyle="--")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    plt.tight_layout()
    save_path = os.path.join(RESULTS_DIR, "timing_comparison.png")
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved timing chart -> {save_path}")


def run_efficiency_benchmarks():
    print("=" * 60)
    print("EFFICIENCY OPTIMIZATION & BENCHMARKS")
    print("=" * 60)

    cache_result = benchmark_query_caching()
    compression_result = benchmark_posting_compression()
    skip_results = benchmark_skip_pointers()
    faiss_result = benchmark_faiss_vs_bruteforce()
    timing_results = benchmark_retrieval_methods()

    plot_timing_comparison(timing_results)

    print("\n" + "=" * 60)
    print("EFFICIENCY SUMMARY")
    print("=" * 60)
    print(f"\n  Query Caching Speedup:        {cache_result['speedup']:.2f}x")
    print(f"  Posting Compression Savings:  {(1-compression_result['ratio'])*100:.1f}%")
    if faiss_result:
        print(f"  FAISS vs Brute-Force Speedup: {faiss_result['speedup']:.2f}x")

    print("\n  TECHNIQUE EXPLANATIONS:")
    print("  1. Query Caching (LRU): Stores recent query results in memory.")
    print("     Repeated queries are served instantly without re-computation.")
    print("     Effective when users issue similar or identical queries.")
    print("  2. Variable-Byte (VByte) Compression: Encodes posting list gaps")
    print("     using fewer bytes for small numbers. Reduces index storage")
    print("     significantly while maintaining fast decompression.")
    print("  3. Skip Pointers: Augment sorted posting lists with forward")
    print("     pointers that allow skipping irrelevant segments during")
    print("     intersection, reducing comparison operations.")
    print("  4. FAISS (Facebook AI Similarity Search): Optimized library for")
    print("     dense vector similarity search. IndexFlatIP uses exact inner")
    print("     product search with SIMD optimizations for speed.")

    return {
        "caching": cache_result,
        "compression": compression_result,
        "skip_pointers": skip_results,
        "faiss": faiss_result,
        "timing": timing_results,
    }


if __name__ == "__main__":
    run_efficiency_benchmarks()
