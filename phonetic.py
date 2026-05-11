"""
phonetic.py - Step 5: Phonetic Matching
=======================================
Build:
    1) Soundex encoder
    2) Metaphone encoder
    3) Phonetic Index

Goal:
    Map similar sounding words together for tolerant retrieval
"""

import os
import json
from collections import defaultdict

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

VOCAB_PATH = "data/positional_index.json"

SOUNDEX_INDEX_PATH   = "data/soundex_index.json"
METAPHONE_INDEX_PATH = "data/metaphone_index.json"


# ---------------------------------------------------------------------------
# Loading Vocabulary
# ---------------------------------------------------------------------------

def load_vocabulary(path):
    with open(path, "r", encoding="utf-8") as f:
        index = json.load(f)

    return list(index.keys())  # terms only


# ---------------------------------------------------------------------------
# Soundex Algorithm
# ---------------------------------------------------------------------------

def soundex(term):
    """
    Classic Soundex implementation.

    Steps:
    1. Keep first letter
    2. Map letters → digits
    3. Remove duplicates
    4. Pad to length 4
    """

    term = term.upper()

    if not term:
        return ""

    # Soundex mapping
    mapping = {
        "BFPV": "1",
        "CGJKQSXZ": "2",
        "DT": "3",
        "L": "4",
        "MN": "5",
        "R": "6"
    }

    def encode_char(c):
        for key in mapping:
            if c in key:
                return mapping[key]
        return "0"

    first_letter = term[0]

    encoded = [encode_char(c) for c in term]

    # Remove consecutive duplicates
    filtered = [encoded[0]]
    for i in range(1, len(encoded)):
        if encoded[i] != encoded[i-1]:
            filtered.append(encoded[i])

    # Remove zeros
    filtered = [x for x in filtered if x != "0"]

    # Replace first digit with letter
    code = first_letter + "".join(filtered[1:])

    # Pad or trim to 4 chars
    return (code + "000")[:4]


# ---------------------------------------------------------------------------
# Simple Metaphone (lightweight version)
# ---------------------------------------------------------------------------

def simple_metaphone(term):
    """
    Simplified Metaphone.

    Not full implementation, but enough for IR project.
    """

    term = term.lower()

    replacements = [
        ("ph", "f"),
        ("ght", "t"),
        ("gn", "n"),
        ("kn", "n"),
        ("wr", "r"),
        ("wh", "w"),
        ("ck", "k"),
        ("c", "k"),
        ("q", "k"),
        ("x", "ks"),
        ("z", "s"),
    ]

    for old, new in replacements:
        term = term.replace(old, new)

    # Remove vowels except first char
    result = term[0]
    for c in term[1:]:
        if c not in "aeiou":
            result += c

    return result


# ---------------------------------------------------------------------------
# Build Phonetic Index
# ---------------------------------------------------------------------------

def build_phonetic_index(vocab, encoder):
    """
    phonetic_code → [terms]
    """
    index = defaultdict(list)

    for term in vocab:
        code = encoder(term)

        if term not in index[code]:
            index[code].append(term)

    return index


# ---------------------------------------------------------------------------
# Persistence
# ---------------------------------------------------------------------------

def save_json(data, path):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)

    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False)

    print(f"Saved -> {path}")


# ---------------------------------------------------------------------------
# Debug
# ---------------------------------------------------------------------------

def show_samples(soundex_idx, metaphone_idx):
    print("\n--- Soundex Samples ---")
    for i, (code, words) in enumerate(soundex_idx.items()):
        print(f"{code} -> {words[:5]}")
        if i == 3:
            break

    print("\n--- Metaphone Samples ---")
    for i, (code, words) in enumerate(metaphone_idx.items()):
        print(f"{code} -> {words[:5]}")
        if i == 3:
            break


# ---------------------------------------------------------------------------
# Entry Point
# ---------------------------------------------------------------------------

def run_phonetic():
    print("=" * 60)
    print("STEP 5 - Phonetic Matching")
    print("=" * 60)

    vocab = load_vocabulary(VOCAB_PATH)

    soundex_idx   = build_phonetic_index(vocab, soundex)
    metaphone_idx = build_phonetic_index(vocab, simple_metaphone)

    save_json(soundex_idx, SOUNDEX_INDEX_PATH)
    save_json(metaphone_idx, METAPHONE_INDEX_PATH)

    show_samples(soundex_idx, metaphone_idx)

    return soundex_idx, metaphone_idx


if __name__ == "__main__":
    run_phonetic()