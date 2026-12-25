"""Show which documents each class can see in the search index.

Usage (from the repo root, after building the index):
    python evaluation/check_filter.py
"""
import sys
from pathlib import Path

import chromadb

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "rag"))
from build_index import CLASSES, COLLECTION, DB_DIR  # noqa: E402

collection = chromadb.PersistentClient(path=DB_DIR).get_collection(COLLECTION)
for level in CLASSES:
    metas = collection.get(where={f"class_{level}": True},
                           include=["metadatas"])["metadatas"]
    print(f"\nClass {level}:")
    for title in sorted({m["title"] for m in metas}) or ["(nothing)"]:
        print(f"  - {title}")