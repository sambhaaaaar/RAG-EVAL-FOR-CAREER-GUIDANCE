"""Print what search returns for a few fixed questions.

Usage (from the repo root):
    python evaluation/check_retrieval.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "rag"))
from search import search  # noqa: E402

QUESTIONS = [
    "What is CUET?",
    "What is NEET?",
    "What is the eligibility for NEET?",
    "What is the application fee for CUET?",
    "What is the last date to apply for NEET?",
    "How do I make biryani?",
]

for question in QUESTIONS:
    hit = search(question, {"class_level": "12"})
    print(f"\n=== {question}")
    if not hit:
        print("(no context)")
        continue
    print(f"{hit['title']} | page {hit['page']} | distance {hit['distance']:.3f}")
    print(" ".join(hit["text"].split()))