"""Chunk the cleaned text files and load them into ChromaDB.

Usage (from the repo root):
    python rag/build_index.py
"""
import csv
import re
from collections import Counter
from pathlib import Path

import chromadb

PROCESSED = Path("data/processed")
TAGS_FILE = Path("data/sources.csv")   # file,title,class_level,stream,state
DB_DIR = "data/index"
COLLECTION = "career_docs"
MAX_WORDS = 160
HARD_MAX_WORDS = 200
OVERLAP_LINES = 2
MIN_WORDS = 25       # smaller chunks are usually headings or captions
EDGE_LINES = 3       # where page headers and footers sit


def read_document(path):
    """Split a cleaned file into its header fields and body."""
    head, body = path.read_text(encoding="utf-8").split("\n---\n", 1)
    meta = dict(line.split(": ", 1) for line in head.splitlines())
    return meta, body


def chunk_page(text):
    """Group whole lines into chunks of about MAX_WORDS words.

    Lines are never cut, so a table row stays in one piece.
    """
    chunks, current, fresh = [], [], 0
    for line in text.splitlines():
        words = sum(len(x.split()) for x in current) + len(line.split())
        if fresh and words > MAX_WORDS:
            chunks.append("\n".join(current))
            current, fresh = current[-OVERLAP_LINES:], 0
        current.append(line)
        fresh += 1
    if fresh:
        chunks.append("\n".join(current))
        # Join a short last piece to the one before it, if they still fit.
        if len(chunks) > 1:
            merged = chunks[-2].splitlines() + current[-fresh:]
            text = "\n".join(merged)
            if len(text.split()) <= HARD_MAX_WORDS:
                chunks[-2:] = [text]
    return chunks


def line_key(line):
    """Ignore numbers, so 'Page | 68' and 'Page | 69' count as the same line."""
    return re.sub(r"\d+", "#", line.lower()).strip()


def drop_headers(pages):
    """Remove lines repeated at the top or bottom of many pages."""
    if len(pages) < 5:
        return pages
    counts = Counter()
    for lines in pages:
        counts.update({line_key(x)
                       for x in lines[:EDGE_LINES] + lines[-EDGE_LINES:]})
    repeated = {k for k, n in counts.items() if n > 0.3 * len(pages)}
    return [[x for i, x in enumerate(lines)
             if not (line_key(x) in repeated and len(x.split()) <= 12
                     and (i < EDGE_LINES or i >= len(lines) - EDGE_LINES))]
            for lines in pages]


def chunk_document(body):
    """Return a list of (page_number, chunk_text)."""
    parts = re.split(r"^\[page (\d+)\]$", body, flags=re.M)
    numbers = [int(n) for n in parts[1::2]]
    pages = drop_headers([[x for x in t.strip().splitlines() if "....." not in x]
                          for t in parts[2::2]])
    chunks = [(number, chunk)
              for number, lines in zip(numbers, pages)
              for chunk in chunk_page("\n".join(lines))]
    useful = [c for c in chunks if len(c[1].split()) >= MIN_WORDS]
    # A very short document is still worth keeping.
    return useful or chunks


CLASSES = ["9", "10", "11", "12", "college"]
STREAMS = ["science", "commerce", "humanities"]


def parse_values(text, allowed, filename):
    """'9 to 12', '9-10', '9;11' or 'all' -> the set of values meant."""
    text = (text or "all").strip().lower()
    if text == "all":
        return set(allowed)
    values = set()
    for part in text.split(";"):
        ends = [x.strip() for x in re.split(r"-|\bto\b", part)]
        if (len(ends) > 2 or any(x not in allowed for x in ends)
                or allowed.index(ends[0]) > allowed.index(ends[-1])):
            raise SystemExit(f"sources.csv, {filename}: cannot read '{text}'")
        values.update(allowed[allowed.index(ends[0]):allowed.index(ends[-1]) + 1])
    return values


def flags(tag, filename):
    """One True/False field per class and stream, so filters can match any."""
    classes = parse_values(tag.get("class_level"), CLASSES, filename)
    streams = parse_values(tag.get("stream"), STREAMS, filename)
    return {**{f"class_{c}": c in classes for c in CLASSES},
            **{f"stream_{s}": s in streams for s in STREAMS}}


def load_tags():
    if not TAGS_FILE.exists():
        return {}
    with TAGS_FILE.open(encoding="utf-8-sig", newline="") as f:
        return {row["file"]: row for row in csv.DictReader(f)}


def main():
    tags = load_tags()
    ids, texts, metas = [], [], []
    for path in sorted(PROCESSED.glob("*.txt")):
        meta, body = read_document(path)
        tag = tags.get(meta["file"], {})
        if not tag:
            print(f"No tags for {meta['file']}, using 'all'")
        for i, (page, text) in enumerate(chunk_document(body)):
            ids.append(f"{path.stem}-{i}")
            texts.append(text)
            metas.append({
                "title": (tag.get("title") or path.stem).strip(),
                "source_url": meta["source_url"],
                "retrieved": meta["retrieved"],
                "page": page,
                "state": (tag.get("state") or "all").strip().lower(),
                **flags(tag, meta["file"]),
            })
    if not ids:
        raise SystemExit(f"No text found in {PROCESSED}")

    client = chromadb.PersistentClient(path=DB_DIR)
    # Rebuild from scratch so deleted or changed documents do not linger.
    if COLLECTION in [c.name for c in client.list_collections()]:
        client.delete_collection(COLLECTION)
    collection = client.create_collection(
        COLLECTION, configuration={"hnsw": {"space": "cosine"}})
    for start in range(0, len(ids), 500):
        end = start + 500
        collection.add(ids=ids[start:end], documents=texts[start:end],
                       metadatas=metas[start:end])
    print(f"Indexed {len(ids)} chunks")


if __name__ == "__main__":
    main()
