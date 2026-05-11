"""
search.py - Step 7: Search Engine
=================================
Supports:
    - Boolean Search (AND, OR)
    - Phrase Search
    - Ranked Retrieval (TF-IDF Cosine Similarity)
    - Query Correction Integration
"""

import json
import math

from collections import defaultdict

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

POS_INDEX_PATH   = "data/positional_index.json"
TFIDF_INDEX_PATH = "data/tfidf_index.json"
DOC_NORMS_PATH   = "data/doc_norms.json"
DOCS_PATH        = "data/documents.json"

# phonetic + correction
SOUNDEX_INDEX_PATH   = "data/soundex_index.json"
METAPHONE_INDEX_PATH = "data/metaphone_index.json"

TOP_K = 5


# ---------------------------------------------------------------------------
# Loaders
# ---------------------------------------------------------------------------

def load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


# ---------------------------------------------------------------------------
# Query Correction (imported logic)
# ---------------------------------------------------------------------------

def simple_tokenize(q):
    return q.lower().split()


def edit_distance(s1, s2):
    n, m = len(s1), len(s2)
    dp = [[0]*(m+1) for _ in range(n+1)]

    for i in range(n+1): dp[i][0] = i
    for j in range(m+1): dp[0][j] = j

    for i in range(1, n+1):
        for j in range(1, m+1):
            cost = 0 if s1[i-1] == s2[j-1] else 1
            dp[i][j] = min(
                dp[i-1][j] + 1,
                dp[i][j-1] + 1,
                dp[i-1][j-1] + cost
            )
    return dp[n][m]


def soundex(term):
    term = term.upper()
    if not term: return ""

    mapping = {
        "BFPV":"1","CGJKQSXZ":"2","DT":"3",
        "L":"4","MN":"5","R":"6"
    }

    def enc(c):
        for k in mapping:
            if c in k: return mapping[k]
        return "0"

    first = term[0]
    encs = [enc(c) for c in term]

    filtered = [encs[0]]
    for i in range(1, len(encs)):
        if encs[i] != encs[i-1]:
            filtered.append(encs[i])

    filtered = [x for x in filtered if x != "0"]
    code = first + "".join(filtered[1:])
    return (code + "000")[:4]


def simple_metaphone(term):
    term = term.lower()
    for old, new in [
        ("ph","f"),("ght","t"),("kn","n"),
        ("wr","r"),("ck","k"),("c","k"),
        ("q","k"),("x","ks"),("z","s")
    ]:
        term = term.replace(old, new)

    res = term[0]
    for c in term[1:]:
        if c not in "aeiou":
            res += c
    return res


def correct_query(query, vocab, sx_idx, mp_idx):
    tokens = simple_tokenize(query)
    corrected = []

    for t in tokens:
        if t in vocab:
            corrected.append(t)
            continue

        candidates = set()
        candidates.update(sx_idx.get(soundex(t), []))
        candidates.update(mp_idx.get(simple_metaphone(t), []))

        best = t
        best_dist = math.inf

        for c in candidates:
            d = edit_distance(t, c)
            if d < best_dist and d <= 2:
                best = c
                best_dist = d

        corrected.append(best)

    return corrected


# ---------------------------------------------------------------------------
# Boolean Search
# ---------------------------------------------------------------------------

def boolean_search(query_tokens, pos_index, operator="AND"):
    result_sets = []

    for term in query_tokens:
        postings = pos_index.get(term, {})
        result_sets.append(set(map(int, postings.keys())))

    if not result_sets:
        return set()

    if operator == "AND":
        return set.intersection(*result_sets)
    else:
        return set.union(*result_sets)


# ---------------------------------------------------------------------------
# Phrase Search
# ---------------------------------------------------------------------------

def phrase_search(query_tokens, pos_index):
    postings_lists = []

    for term in query_tokens:
        postings_lists.append(pos_index.get(term, {}))

    result_docs = set(postings_lists[0].keys())

    for doc_id in result_docs:
        positions = postings_lists[0][str(doc_id)]

        for i in range(1, len(query_tokens)):
            next_positions = postings_lists[i].get(str(doc_id), [])
            positions = [p+1 for p in positions if p+1 in next_positions]

            if not positions:
                break

        if positions:
            yield int(doc_id)


# ---------------------------------------------------------------------------
# Ranked Retrieval
# ---------------------------------------------------------------------------

def compute_query_vector(query_tokens, idf):
    tf = defaultdict(int)

    for t in query_tokens:
        tf[t] += 1

    q_vec = {}
    for t, freq in tf.items():
        q_vec[t] = freq * idf.get(t, 0)

    return q_vec


def cosine_similarity(q_vec, tfidf_index, doc_norms):
    scores = defaultdict(float)

    for term, q_weight in q_vec.items():
        postings = tfidf_index.get(term, {})

        for doc_id, d_weight in postings.items():
            scores[int(doc_id)] += q_weight * d_weight

    for doc_id in scores:
        scores[doc_id] /= (doc_norms.get(str(doc_id), 1e-9))

    return scores


# ---------------------------------------------------------------------------
# Main Search
# ---------------------------------------------------------------------------

def search(query):
    pos_index = load_json(POS_INDEX_PATH)
    tfidf_index = load_json(TFIDF_INDEX_PATH)
    doc_norms = load_json(DOC_NORMS_PATH)
    docs = load_json(DOCS_PATH)

    sx_idx = load_json(SOUNDEX_INDEX_PATH)
    mp_idx = load_json(METAPHONE_INDEX_PATH)

    vocab = set(pos_index.keys())

    print("\nOriginal Query:", query)

    # Correction
    tokens = correct_query(query, vocab, sx_idx, mp_idx)
    print("Corrected Query:", " ".join(tokens))

    # Phrase
    if '"' in query:
        tokens = query.replace('"', '').split()
        results = list(phrase_search(tokens, pos_index))
        return results

    # Boolean
    if "AND" in query or "OR" in query:
        operator = "AND" if "AND" in query else "OR"
        tokens = [t.lower() for t in query.split() if t not in ["AND", "OR"]]
        return list(boolean_search(tokens, pos_index, operator))

    # Ranked
    idf = {}
    for term in tfidf_index:
        idf[term] = 1  # approximate (we already baked tf-idf)

    q_vec = compute_query_vector(tokens, idf)
    scores = cosine_similarity(q_vec, tfidf_index, doc_norms)

    ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)

    return ranked[:TOP_K]


# ---------------------------------------------------------------------------
# Display
# ---------------------------------------------------------------------------

def display_results(results, docs):
    print("\n--- Results ---")

    for r in results:
        if isinstance(r, tuple):
            doc_id, score = r
        else:
            doc_id, score = r, None

        doc = docs[doc_id]

        print(f"\n[{doc_id}] {doc['title']}")
        if score:
            print(f"Score: {score:.4f}")
        print(doc["content"][:150], "...")


# ---------------------------------------------------------------------------
# Entry Point
# ---------------------------------------------------------------------------

def run_search():
    docs = load_json(DOCS_PATH)

    queries = [
        "artifical inteligence",
        "machine AND learning",
        '"machine learning"',
        "deep neural network"
    ]

    for q in queries:
        results = search(q)
        display_results(results, docs)


if __name__ == "__main__":
    run_search()