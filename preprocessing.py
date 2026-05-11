"""
preprocessing.py - Step 2: Text Preprocessing
=============================================
Input   : data/documents.json  (raw scraped documents)
Output  : data/processed_docs.json (tokenized + cleaned documents)

Pipeline:
    Raw Text → Normalize → Tokenize → Stopword Removal → Lemmatization

Libraries:
  - nltk          : tokenization + stopwords + lemmatization
  - re            : regex cleaning
  - json          : data I/O
"""

import os
import json
import re
from collections import Counter

import nltk
from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

# ---------------------------------------------------------------------------
# NLTK Setup (run once)
# ---------------------------------------------------------------------------

def setup_nltk():
    """
    Download required NLTK resources if not already installed.
    """
    nltk.download("punkt")
    nltk.download("stopwords")
    nltk.download("wordnet")
    nltk.download("omw-1.4")


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

INPUT_PATH  = "data/documents.json"
OUTPUT_PATH = "data/processed_docs.json"

# Stopwords (English)
STOPWORDS = set(stopwords.words("english"))

lemmatizer = WordNetLemmatizer()

# ---------------------------------------------------------------------------
# Text Cleaning
# ---------------------------------------------------------------------------

def normalize_text(text):
    """
    Normalize text before tokenization.

    Steps:
    - Lowercase (case folding)
    - Remove non-alphabetic characters
    - Remove extra whitespace

    Why?
    - "AI" and "ai" should be same term
    - Numbers/punctuation add noise to IR
    """
    text = text.lower()

    # Keep only letters (important IR decision)
    text = re.sub(r"[^a-z\s]", " ", text)

    # Collapse multiple spaces
    text = re.sub(r"\s+", " ", text).strip()

    return text


# ---------------------------------------------------------------------------
# Tokenization + Cleaning
# ---------------------------------------------------------------------------

def tokenize(text):
    """
    Convert text → tokens.

    Using NLTK word_tokenize:
    - Handles punctuation better than simple split
    """
    return word_tokenize(text)


def remove_stopwords(tokens):
    """
    Remove common words (the, is, in, ...)

    Why?
    - They don't carry meaning
    - Reduce index size
    """
    return [t for t in tokens if t not in STOPWORDS and len(t) > 2]


def lemmatize_tokens(tokens):
    """
    Convert tokens → base form

    Example:
        running → run
        models  → model
    """
    return [lemmatizer.lemmatize(t) for t in tokens]


# ---------------------------------------------------------------------------
# Full Pipeline
# ---------------------------------------------------------------------------

def preprocess_text(text):
    """
    Full preprocessing pipeline.
    """
    text   = normalize_text(text)
    tokens = tokenize(text)
    tokens = remove_stopwords(tokens)
    tokens = lemmatize_tokens(tokens)

    return tokens


# ---------------------------------------------------------------------------
# Document Processing
# ---------------------------------------------------------------------------

def process_documents(docs):
    """
    Apply preprocessing to all documents.

    Output structure:
    {
        id,
        title,
        url,
        tokens,
        term_freq
    }
    """
    processed = []

    for doc in docs:
        tokens = preprocess_text(doc["content"])

        term_freq = Counter(tokens)

        processed_doc = {
            "id"       : doc["id"],
            "title"    : doc["title"],
            "url"      : doc["url"],
            "tokens"   : tokens,
            "length"   : len(tokens),
            "tf"       : dict(term_freq),
        }

        processed.append(processed_doc)

    return processed


# ---------------------------------------------------------------------------
# Persistence
# ---------------------------------------------------------------------------

def save_processed(docs, path):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)

    with open(path, "w", encoding="utf-8") as f:
        json.dump(docs, f, ensure_ascii=False, indent=2)

    print(f"Saved processed docs -> {path}")


def load_raw_documents(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


# ---------------------------------------------------------------------------
# Debug / Inspection
# ---------------------------------------------------------------------------

def show_sample(processed_docs):
    """
    Show sample document for verification.
    """
    if not processed_docs:
        return

    doc = processed_docs[0]

    print("\n--- Sample Processed Document ---")
    print(f"id      : {doc['id']}")
    print(f"title   : {doc['title']}")
    print(f"tokens  : {doc['tokens'][:30]}")
    print(f"length  : {doc['length']}")
    print(f"top tf  : {list(doc['tf'].items())[:10]}")


def corpus_statistics(processed_docs):
    """
    Show corpus-level stats.
    """
    lengths = [d["length"] for d in processed_docs]

    vocab = set()
    for d in processed_docs:
        vocab.update(d["tokens"])

    print("\n--- Corpus Statistics ---")
    print(f"Total docs      : {len(processed_docs)}")
    print(f"Avg tokens/doc  : {sum(lengths)//len(lengths)}")
    print(f"Vocabulary size : {len(vocab)}")


# ---------------------------------------------------------------------------
# Entry Point
# ---------------------------------------------------------------------------

def run_preprocessing():
    print("=" * 60)
    print("STEP 2 - Text Preprocessing")
    print("=" * 60)

    setup_nltk()

    docs = load_raw_documents(INPUT_PATH)

    processed_docs = process_documents(docs)

    save_processed(processed_docs, OUTPUT_PATH)

    show_sample(processed_docs)
    corpus_statistics(processed_docs)

    return processed_docs


if __name__ == "__main__":
    run_preprocessing()



    