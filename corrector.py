"""
corrector.py - Step 6: Query Correction (Tolerant Retrieval)
============================================================
Goal:
Fix misspelled queries using:
1) Phonetic matching  (Soundex + Metaphone)
2) Edit distance <= 2 (Levenshtein)
3) Jaccard similarity (bigram overlap, used as tiebreaker)
4) Vocab fallback scan (NEW) — if phonetic finds nothing, scan
   vocab directly for words within edit distance <= 2

Pipeline:
Query → Tokens → Candidates → Scoring → Corrected Query
"""

import json
import math
from collections import defaultdict

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

VOCAB_PATH         = "data/positional_index.json"
SOUNDEX_INDEX_PATH = "data/soundex_index.json"
METAPHONE_INDEX_PATH = "data/metaphone_index.json"

MAX_EDIT_DISTANCE = 3   # threshold

# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------

def load_vocab(path):
    with open(path, "r", encoding="utf-8") as f:
        return set(json.load(f).keys())

def load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)

# ---------------------------------------------------------------------------
# Tokenization (simple for query)
# ---------------------------------------------------------------------------

def tokenize_query(query):
    return query.lower().split()

# ---------------------------------------------------------------------------
# Levenshtein Distance
# ---------------------------------------------------------------------------

def edit_distance(s1, s2):
    """
    Classic DP implementation.
    Time: O(n*m)
    Early-exit: if the minimum possible distance in a row already
    exceeds MAX_EDIT_DISTANCE we stop immediately (optimisation).
    """
    n, m = len(s1), len(s2)

    # Quick length check — impossible to be within threshold
    if abs(n - m) > MAX_EDIT_DISTANCE:
        return abs(n - m)

    dp = [[0] * (m + 1) for _ in range(n + 1)]

    for i in range(n + 1):
        dp[i][0] = i
    for j in range(m + 1):
        dp[0][j] = j

    for i in range(1, n + 1):
        row_min = math.inf
        for j in range(1, m + 1):
            cost = 0 if s1[i - 1] == s2[j - 1] else 1
            dp[i][j] = min(
                dp[i - 1][j] + 1,
                dp[i][j - 1] + 1,
                dp[i - 1][j - 1] + cost,
            )
            if dp[i][j] < row_min:
                row_min = dp[i][j]
        if row_min > MAX_EDIT_DISTANCE:
            return row_min   # early exit

    return dp[n][m]

# ---------------------------------------------------------------------------
# Jaccard Similarity  (NEW)
# ---------------------------------------------------------------------------

def jaccard_similarity(s1, s2, n=2):
    """
    Jaccard similarity between two strings using character n-grams.
    Returns float in [0.0, 1.0] — higher means more similar.
    """
    def ngrams(s, k):
        return set(s[i:i + k] for i in range(len(s) - k + 1))

    a = ngrams(s1, n)
    b = ngrams(s2, n)

    if not a and not b:
        return 1.0
    if not a or not b:
        return 0.0

    return len(a & b) / len(a | b)

# ---------------------------------------------------------------------------
# Phonetic Encoders
# ---------------------------------------------------------------------------

def soundex(term):
    term = term.upper()
    if not term:
        return ""

    mapping = {
        "BFPV":     "1",
        "CGJKQSXZ": "2",
        "DT":       "3",
        "L":        "4",
        "MN":       "5",
        "R":        "6",
    }

    def enc(c):
        for k in mapping:
            if c in k:
                return mapping[k]
        return "0"

    first   = term[0]
    encoded = [enc(c) for c in term]

    filtered = [encoded[0]]
    for i in range(1, len(encoded)):
        if encoded[i] != encoded[i - 1]:
            filtered.append(encoded[i])

    filtered = [x for x in filtered if x != "0"]
    code = first + "".join(filtered[1:])
    return (code + "000")[:4]


def simple_metaphone(term):
    term = term.lower()
    replacements = [
        ("ph", "f"), ("ght", "t"), ("gn", "n"),
        ("kn", "n"), ("wr", "r"), ("ck", "k"),
        ("c",  "k"), ("q",  "k"), ("x",  "ks"), ("z", "s"),
    ]
    for old, new in replacements:
        term = term.replace(old, new)

    result = term[0]
    for c in term[1:]:
        if c not in "aeiou":
            result += c
    return result

# ---------------------------------------------------------------------------
# Candidate Generation
# ---------------------------------------------------------------------------

def get_phonetic_candidates(term, soundex_idx, metaphone_idx):
    """Words sharing the same Soundex OR Metaphone code as term."""
    candidates = set()
    sx = soundex(term)
    mp = simple_metaphone(term)
    candidates.update(soundex_idx.get(sx, []))
    candidates.update(metaphone_idx.get(mp, []))
    return candidates


def get_vocab_fallback_candidates(term, vocab):
    """
    NEW — Fallback when phonetic matching returns nothing.
    Scans the vocabulary directly and collects every word whose
    edit distance to `term` is <= MAX_EDIT_DISTANCE.

    To keep it fast we only check words whose length is within
    MAX_EDIT_DISTANCE characters of `term` (length-filter).
    """
    candidates = set()
    term_len   = len(term)

    for word in vocab:
        # Length filter: skip words that are definitely too far away
        if abs(len(word) - term_len) > MAX_EDIT_DISTANCE:
            continue
        dist = edit_distance(term, word)
        if dist <= MAX_EDIT_DISTANCE:
            candidates.add(word)

    return candidates

# ---------------------------------------------------------------------------
# Top Candidates Selection  (NEW — multi-choice aware)
# ---------------------------------------------------------------------------

def get_top_candidates(term, candidates, vocab, top_n=5):
    """
    Return up to top_n corrections ranked by:
      1) Edit distance  (ascending)
      2) Jaccard similarity (descending, tiebreaker)

    Only keeps candidates with edit_distance <= MAX_EDIT_DISTANCE.
    """
    scored = []
    for cand in candidates:
        dist = edit_distance(term, cand)
        if dist <= MAX_EDIT_DISTANCE:
            jac = jaccard_similarity(term, cand)
            scored.append((cand, dist, jac))

    # Sort: lower edit distance first, higher Jaccard as tiebreaker
    scored.sort(key=lambda x: (x[1], -x[2]))
    return [cand for cand, _, _ in scored[:top_n]]

# ---------------------------------------------------------------------------
# Best Candidate Selection  (backward compatibility)
# ---------------------------------------------------------------------------

def choose_best(term, candidates, vocab):
    """
    Select the single best correction (edit distance + Jaccard).
    Kept so existing callers (main.py, test_queries.py) still work.
    """
    best      = term
    best_dist = math.inf
    best_jac  = -1.0

    for cand in candidates:
        dist = edit_distance(term, cand)
        if dist <= MAX_EDIT_DISTANCE:
            jac = jaccard_similarity(term, cand)
            if dist < best_dist or (dist == best_dist and jac > best_jac):
                best      = cand
                best_dist = dist
                best_jac  = jac

    if term in vocab:
        return term
    return best

# ---------------------------------------------------------------------------
# Full Correction Pipeline  (original — unchanged)
# ---------------------------------------------------------------------------

def correct_query(query, vocab, soundex_idx, metaphone_idx):
    tokens    = tokenize_query(query)
    corrected = []
    for token in tokens:
        if token in vocab:
            corrected.append(token)
            continue
        candidates  = get_phonetic_candidates(token, soundex_idx, metaphone_idx)
        candidates |= get_vocab_fallback_candidates(token, vocab)
        best = choose_best(token, candidates, vocab)
        corrected.append(best)
    return " ".join(corrected)

# ---------------------------------------------------------------------------
# Multi-Choice Correction  (NEW — used by app.py for the Streamlit UI)
# ---------------------------------------------------------------------------

def get_correction_candidates(query, vocab, soundex_idx, metaphone_idx, top_n=5):
    """
    Returns  {original_token: [candidate1, candidate2, ...]}
    for every token in the query.

    ┌─ token already in vocab  →  [token]          (no radio shown)
    ├─ phonetic candidates found  →  top-N ranked   (radio shown)
    ├─ phonetic found nothing     →  vocab fallback scan  (radio shown)
    └─ nothing found at all       →  [token]        (no radio shown)

    Candidates are ranked by: edit_distance ASC, jaccard DESC.
    Only candidates with edit_distance <= 2 are included.
    """
    tokens = tokenize_query(query)
    result = {}

    for token in tokens:
        # ── already correct ───────────────────────────────────────────────
        if token in vocab:
            result[token] = [token]
            continue

        # ── phonetic + edit-distance scan (combined for max recall) ────────
        candidates  = get_phonetic_candidates(token, soundex_idx, metaphone_idx)
        candidates |= get_vocab_fallback_candidates(token, vocab)

        top = get_top_candidates(token, candidates, vocab, top_n)
        result[token] = top if top else [token]

    return result

# ---------------------------------------------------------------------------
# Debug / Testing
# ---------------------------------------------------------------------------

def test_examples(vocab, sx_idx, mp_idx):
    examples = [
        "robrt langdon",
        "artifical inteligence",
        "machin learnng",
    ]
    print("\n--- Correction Examples ---")
    for q in examples:
        corrected = correct_query(q, vocab, sx_idx, mp_idx)
        print(f"  {q!r}  →  {corrected!r}")

# ---------------------------------------------------------------------------
# Entry Point
# ---------------------------------------------------------------------------

def run_corrector():
    print("=" * 60)
    print("STEP 6 - Query Correction")
    print("=" * 60)

    vocab  = load_vocab(VOCAB_PATH)
    sx_idx = load_json(SOUNDEX_INDEX_PATH)
    mp_idx = load_json(METAPHONE_INDEX_PATH)

    test_examples(vocab, sx_idx, mp_idx)
    return vocab, sx_idx, mp_idx


if __name__ == "__main__":
    run_corrector()