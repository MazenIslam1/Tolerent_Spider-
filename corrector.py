"""
corrector.py - Step 6: Query Correction (Tolerant Retrieval)
============================================================
Goal:
    Fix misspelled queries using:
        1) Phonetic matching
        2) Edit distance (Levenshtein)

Pipeline:
    Query → Tokens → Candidates → Scoring → Corrected Query
"""

import json
import math
from collections import defaultdict

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

VOCAB_PATH          = "data/positional_index.json"
SOUNDEX_INDEX_PATH  = "data/soundex_index.json"
METAPHONE_INDEX_PATH= "data/metaphone_index.json"

MAX_EDIT_DISTANCE = 2   # threshold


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
    Classic DP implementation
    Time: O(n*m)
    """

    n, m = len(s1), len(s2)

    dp = [[0]*(m+1) for _ in range(n+1)]

    for i in range(n+1):
        dp[i][0] = i
    for j in range(m+1):
        dp[0][j] = j

    for i in range(1, n+1):
        for j in range(1, m+1):

            cost = 0 if s1[i-1] == s2[j-1] else 1

            dp[i][j] = min(
                dp[i-1][j] + 1,      # delete
                dp[i][j-1] + 1,      # insert
                dp[i-1][j-1] + cost  # substitute
            )

    return dp[n][m]


# ---------------------------------------------------------------------------
# Phonetic Encoders (reuse logic)
# ---------------------------------------------------------------------------

def soundex(term):
    term = term.upper()
    if not term:
        return ""

    mapping = {
        "BFPV": "1",
        "CGJKQSXZ": "2",
        "DT": "3",
        "L": "4",
        "MN": "5",
        "R": "6"
    }

    def enc(c):
        for k in mapping:
            if c in k:
                return mapping[k]
        return "0"

    first = term[0]
    encoded = [enc(c) for c in term]

    filtered = [encoded[0]]
    for i in range(1, len(encoded)):
        if encoded[i] != encoded[i-1]:
            filtered.append(encoded[i])

    filtered = [x for x in filtered if x != "0"]

    code = first + "".join(filtered[1:])
    return (code + "000")[:4]


def simple_metaphone(term):
    term = term.lower()

    replacements = [
        ("ph", "f"), ("ght", "t"), ("gn", "n"),
        ("kn", "n"), ("wr", "r"), ("ck", "k"),
        ("c", "k"), ("q", "k"), ("x", "ks"), ("z", "s"),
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
    """
    Get candidate words sharing same phonetic code
    """
    candidates = set()

    sx = soundex(term)
    mp = simple_metaphone(term)

    candidates.update(soundex_idx.get(sx, []))
    candidates.update(metaphone_idx.get(mp, []))

    return candidates


# ---------------------------------------------------------------------------
# Best Candidate Selection
# ---------------------------------------------------------------------------

def choose_best(term, candidates, vocab):
    """
    Select best correction using edit distance
    """
    best = term
    best_dist = math.inf

    for cand in candidates:
        dist = edit_distance(term, cand)

        if dist < best_dist and dist <= MAX_EDIT_DISTANCE:
            best = cand
            best_dist = dist

    # fallback: if term already correct
    if term in vocab:
        return term

    return best


# ---------------------------------------------------------------------------
# Full Correction Pipeline
# ---------------------------------------------------------------------------

def correct_query(query, vocab, soundex_idx, metaphone_idx):
    tokens = tokenize_query(query)

    corrected = []

    for token in tokens:
        if token in vocab:
            corrected.append(token)
            continue

        candidates = get_phonetic_candidates(token, soundex_idx, metaphone_idx)

        best = choose_best(token, candidates, vocab)

        corrected.append(best)

    return " ".join(corrected)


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
        print(f"{q}  →  {corrected}")


# ---------------------------------------------------------------------------
# Entry Point
# ---------------------------------------------------------------------------

def run_corrector():
    print("=" * 60)
    print("STEP 6 - Query Correction")
    print("=" * 60)

    vocab = load_vocab(VOCAB_PATH)
    sx_idx = load_json(SOUNDEX_INDEX_PATH)
    mp_idx = load_json(METAPHONE_INDEX_PATH)

    test_examples(vocab, sx_idx, mp_idx)

    return vocab, sx_idx, mp_idx


if __name__ == "__main__":
    run_corrector()