"""
scraper.py - Step 1: Web Scraping
==================================
Target  : Wikipedia articles on AI and related topics
Strategy: Start from seed URLs, follow internal wiki links
          up to a defined limit, extract clean text.
Output  : data/documents.json  (list of {id, title, url, content})

Libraries:
  - requests      : HTTP fetching
  - BeautifulSoup : HTML parsing and text extraction
  - time.sleep    : polite crawling (don't hammer the server)
"""

import os
import json
import time
import requests
from bs4 import BeautifulSoup

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

# Seed articles - broad AI topics for a diverse corpus.
# Wikipedia is chosen because:
#   1. Text-rich and well-structured (<p> tags hold clean prose)
#   2. Legally scrapable (CC BY-SA licence)
#   3. Internal links let us crawl related documents naturally
SEED_URLS = [
    "https://en.wikipedia.org/wiki/Artificial_intelligence",
    "https://en.wikipedia.org/wiki/Machine_learning",
    "https://en.wikipedia.org/wiki/Natural_language_processing",
    "https://en.wikipedia.org/wiki/Neural_network_(machine_learning)",
    "https://en.wikipedia.org/wiki/Deep_learning",
    "https://en.wikipedia.org/wiki/Information_retrieval",
    "https://en.wikipedia.org/wiki/Search_engine_(computing)",
    "https://en.wikipedia.org/wiki/Knowledge_representation_and_reasoning",
    "https://en.wikipedia.org/wiki/Computer_vision",
    "https://en.wikipedia.org/wiki/Robotics",
]

MAX_DOCS        = 30        # total documents to collect (seeds + discovered)
MIN_CONTENT_LEN = 300       # discard stubs shorter than this
CRAWL_DELAY_SEC = 1.0       # wait between requests (polite crawling)
OUTPUT_PATH     = "data/documents.json"

HEADERS = {
    # Identify ourselves - required by Wikipedia's ToS
    "User-Agent": (
        "MiniSearchEngineBot/1.0 "
        "(educational IR project; contact: student@example.com)"
    )
}

# ---------------------------------------------------------------------------
# HTML -> Clean Text Extraction
# ---------------------------------------------------------------------------

def extract_text(soup):
    """
    Pull readable prose from a Wikipedia page.

    Design decisions:
    - Target <div id="mw-content-text"> which holds the article body.
    - Remove <script>, <style>, <table>, <sup> (footnote refs),
      and <span class="mw-editsection"> (edit links) before extraction.
    - Join <p> tags only - Wikipedia prose lives here.
      Tables are skipped: they contain infobox noise (years, units, names)
      that would pollute the inverted index.
    - Paragraphs joined with a single space - preserves sentence boundaries
      without arbitrary newlines that confuse tokenisation later.
    """
    content_div = soup.find("div", {"id": "mw-content-text"})
    if not content_div:
        return ""

    # Remove noisy elements in-place (modifies the parse tree)
    for tag in content_div.find_all(
        ["script", "style", "table", "sup", "figure", "figcaption"]
    ):
        tag.decompose()

    # Remove "[edit]" section links
    for span in content_div.find_all("span", class_="mw-editsection"):
        span.decompose()

    # Collect prose from <p> tags only
    # get_text(separator=" ") handles inline tags like <b>, <i>, <a>
    paragraphs = []
    for p in content_div.find_all("p"):
        text = p.get_text(separator=" ").strip()
        if len(text) > 40:      # skip near-empty paragraphs
            paragraphs.append(text)

    return " ".join(paragraphs)


def extract_title(soup):
    """Extract article title from <h1 id='firstHeading'>."""
    h1 = soup.find("h1", {"id": "firstHeading"})
    return h1.get_text(strip=True) if h1 else "Untitled"


def extract_wiki_links(soup, base_url="https://en.wikipedia.org"):
    """
    Collect internal Wikipedia article links from the page body.

    Filtering rules (each is an IR decision):
    - Must start with /wiki/            -> internal article link
    - No ':' after /wiki/               -> excludes Talk:, File:, Help: pages
    - No '#' in href                    -> excludes section anchors
    These three rules together ensure we only follow real article pages.
    """
    links = []
    content_div = soup.find("div", {"id": "mw-content-text"})
    if not content_div:
        return links

    seen = set()
    for a in content_div.find_all("a", href=True):
        href = a["href"]
        if (
            href.startswith("/wiki/")
            and ":" not in href[6:]
            and "#" not in href
        ):
            full_url = base_url + href
            if full_url not in seen:
                seen.add(full_url)
                links.append(full_url)

    return links


# ---------------------------------------------------------------------------
# HTTP Fetching
# ---------------------------------------------------------------------------

def fetch_page(url):
    """
    Fetch a URL and return a BeautifulSoup object, or None on failure.

    Error handling:
    - 10 s timeout avoids hanging on slow servers.
    - Non-200 status codes are skipped (redirects, 404s, rate limits).
    - Network exceptions are caught and logged so the crawl continues.
    """
    try:
        response = requests.get(url, headers=HEADERS, timeout=10)
        if response.status_code != 200:
            print(f"  [SKIP] HTTP {response.status_code} - {url}")
            return None
        # Wikipedia serves UTF-8; requests detects this from the Content-Type header
        return BeautifulSoup(response.text, "html.parser")
    except requests.RequestException as e:
        print(f"  [ERROR] {e} - {url}")
        return None


# ---------------------------------------------------------------------------
# Main Crawler
# ---------------------------------------------------------------------------

def crawl(seed_urls, max_docs):
    """
    BFS crawler: starts from seeds, discovers and visits linked pages.

    Why BFS (breadth-first search)?
    - Seeds are visited first - they are the most topically relevant documents.
    - Discovered links are queued at the back - they are more peripheral.
    - DFS would dive deep into a single topic and miss breadth.
    - A visited set prevents re-processing the same URL.

    Stops when max_docs documents have been collected (quality gate applied).

    Returns: list of {id, title, url, content} dicts
    """
    queue   = list(seed_urls)   # URLs yet to visit (front = next to visit)
    visited = set()              # URLs already attempted
    docs    = []                 # successfully collected documents
    doc_id  = 0

    while queue and len(docs) < max_docs:
        url = queue.pop(0)      # BFS: always take from the front

        if url in visited:
            continue
        visited.add(url)

        print(f"[{len(docs)+1}/{max_docs}] Fetching: {url}")
        soup = fetch_page(url)
        if soup is None:
            continue

        title   = extract_title(soup)
        content = extract_text(soup)

        # Quality gate: reject stubs, redirect pages, empty articles
        if len(content) < MIN_CONTENT_LEN:
            print(f"  [SKIP] Too short ({len(content)} chars): {title}")
            continue

        doc = {
            "id"     : doc_id,
            "title"  : title,
            "url"    : url,
            "content": content,
        }
        docs.append(doc)
        doc_id += 1

        # BFS expansion: add new links discovered on this page
        new_links = extract_wiki_links(soup)
        for link in new_links:
            if link not in visited:
                queue.append(link)

        # Polite crawling: avoid rate-limiting or getting blocked
        time.sleep(CRAWL_DELAY_SEC)

    print(f"\nCrawl complete. Collected {len(docs)} documents.")
    return docs


# ---------------------------------------------------------------------------
# Persistence
# ---------------------------------------------------------------------------

def save_documents(docs, path):
    """
    Persist documents to JSON.

    Why JSON over CSV?
    - Content fields contain commas, quotes, newlines - CSV escaping is fragile.
    - JSON preserves types natively (int ids, no casting needed).
    - Human-readable and inspectable in any text editor.
    - Directly loadable by downstream Python modules with json.load().
    """
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(docs, f, ensure_ascii=False, indent=2)
    print(f"Saved {len(docs)} documents -> {path}")


def load_documents(path):
    """Load documents from JSON. Called by all downstream modules."""
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


# ---------------------------------------------------------------------------
# Entry Point
# ---------------------------------------------------------------------------

def run_scraper():
    """
    Public entry point called by main.py.
    Returns the document list and saves it to OUTPUT_PATH.
    """
    print("=" * 60)
    print("STEP 1 - Web Scraping")
    print("=" * 60)

    docs = crawl(SEED_URLS, MAX_DOCS)
    save_documents(docs, OUTPUT_PATH)

    # Show a sample document to verify extraction quality
    if docs:
        print("\n--- Sample Document (id=0) ---")
        s = docs[0]
        print(f"  id      : {s['id']}")
        print(f"  title   : {s['title']}")
        print(f"  url     : {s['url']}")
        print(f"  content : {s['content'][:300]}...")
        print(f"  length  : {len(s['content'])} chars")

    # Corpus statistics
    lengths = [len(d["content"]) for d in docs]
    if lengths:
        print("\n--- Corpus Statistics ---")
        print(f"  Total docs      : {len(docs)}")
        print(f"  Avg content len : {sum(lengths) // len(lengths):,} chars")
        print(f"  Min content len : {min(lengths):,} chars")
        print(f"  Max content len : {max(lengths):,} chars")

    return docs


if __name__ == "__main__":
    run_scraper()