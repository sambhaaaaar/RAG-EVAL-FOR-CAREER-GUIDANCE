"""Hybrid search (vector + BM25) with a profile filter.

Usage (from the repo root):
    python rag/search.py "What is CUET?" --class-level 12
"""
import argparse
import re

import chromadb
from rank_bm25 import BM25Okapi

from build_index import COLLECTION, DB_DIR

# Cosine distance above this counts as "not relevant". Starting guess: tune it.
MAX_DISTANCE = 0.6
# Looser limit once the question has already picked a document. A guess: tune it.
MAX_DISTANCE_IN_DOC = 0.8
# Must stay identical to the system prompt used in training.
SYSTEM = ("You are a career guide for Indian school students in classes 9 to 12. "
          "Use simple, kind language. Keep the answer under 150 words. "
          "If you are not sure about a fact, say you are not sure.")


# The embedding model does not know these, so spell them out when searching.
SHORT_FORMS = {
    "cuet": "Common University Entrance Test",
    "neet": "National Eligibility cum Entrance Test",
    "jee": "Joint Entrance Examination",
    "clat": "Common Law Admission Test",
    "nda": "National Defence Academy",
    "iti": "Industrial Training Institute",
}

STOPWORDS = set("""a an and are as at be by can do does for from how i if in is it
me my of on or the to was what when where which who will with you""".split())


def tokenize(text):
    """Lower-case words, without filler words like 'what' and 'is'."""
    return [w for w in re.findall(r"\w+", text.lower()) if w not in STOPWORDS]


def profile_filter(profile):
    """Match documents that apply to this student."""
    clauses = []
    for key, value in profile.items():
        if not value:
            continue
        value = str(value).strip().lower()
        if key == "class_level":
            clauses.append({f"class_{value}": True})
        elif key == "stream":
            clauses.append({f"stream_{value}": True})
        else:
            clauses.append({key: {"$in": [value, "all"]}})
    if len(clauses) > 1:
        return {"$and": clauses}
    return clauses[0] if clauses else None


def expand(question):
    """'What is CUET?' -> 'What is Common University Entrance Test CUET?'"""
    for short, full in SHORT_FORMS.items():
        if full.lower() not in question.lower():
            question = re.sub(rf"\b{short}\b", lambda m: f"{full} {m[0]}",
                              question, flags=re.I)
    return question


def names_same_exam(question, text):
    """If the question names an exam, the chunk must mention that exam."""
    asked = [(short, full) for short, full in SHORT_FORMS.items()
             if re.search(rf"\b{short}\b|{full}", question, flags=re.I)]
    return not asked or any(
        re.search(rf"\b{short}\b|{full}", text, flags=re.I)
        for short, full in asked)


def exams_in(question):
    return [(short, full) for short, full in SHORT_FORMS.items()
            if re.search(rf"\b{short}\b|{full}", question, flags=re.I)]


def topic_of(question):
    """'What is the eligibility for NEET?' -> 'eligibility'"""
    for short, full in SHORT_FORMS.items():
        question = re.sub(rf"{full}|\b{short}\b|\(?\bUG\b\)?", " ", question,
                          flags=re.I)
    return " ".join(tokenize(question))


def rank_chunks(question, profile=None, pool=20):
    """All candidate chunks, best first, before the relevance cut-off."""
    collection = chromadb.PersistentClient(path=DB_DIR).get_collection(COLLECTION)
    where = profile_filter(profile or {})

    allowed = collection.get(where=where, include=["documents", "metadatas"])
    if not allowed["ids"]:
        return []
    docs = dict(zip(allowed["ids"],
                    zip(allowed["documents"], allowed["metadatas"])))

    # Used only for searching; the model still gets the original question.
    query, picked = expand(question), False
    # A scholarship question goes to scholarship documents, even if it names an exam.
    scholarship = "scholarship" in question.lower()
    titles = (["scholarship"] if scholarship
              else [rf"\b{short}\b" for short, _ in exams_in(question)])
    own = {i: d for i, d in docs.items()
           if any(re.search(t, d[1]["title"], flags=re.I) for t in titles)}
    if own:
        docs, picked = own, True
        where = {"title": {"$in": sorted({d[1]["title"] for d in own.values()})}}
        profile_where = profile_filter(profile or {})
        if profile_where:
            where = {"$and": [where, profile_where]}
        if not scholarship:
            query = topic_of(question) or query

    result = collection.query(query_texts=[query], where=where,
                              n_results=min(pool, len(docs)),
                              include=["distances"])
    vector = result["ids"][0]
    distance = dict(zip(vector, result["distances"][0]))

    words = set(tokenize(query))
    tokens = [tokenize(text) for text, _ in docs.values()]
    scores = BM25Okapi(tokens).get_scores(tokenize(query))
    ranked = sorted(zip(scores, docs, tokens), key=lambda x: x[0], reverse=True)
    keyword = [i for _, i, t in ranked if words & set(t)][:pool]

    # Reciprocal rank fusion: a high place in either list counts.
    fused = {}
    for ranking in (vector, keyword):
        for rank, chunk_id in enumerate(ranking):
            fused[chunk_id] = fused.get(chunk_id, 0) + 1 / (60 + rank + 1)

    return [{"text": docs[i][0], "distance": distance.get(i), "picked": picked,
             **docs[i][1]}
            for i in sorted(fused, key=fused.get, reverse=True)]


def search(question, profile=None):
    """Return the single best relevant chunk, or None."""
    for hit in rank_chunks(question, profile):
        limit = MAX_DISTANCE_IN_DOC if hit["picked"] else MAX_DISTANCE
        if (hit["distance"] is not None and hit["distance"] <= limit
                and (hit["picked"] or names_same_exam(question, hit["text"]))):
            return hit
    return None


def model_input(question, profile=None):
    """What Person 1's model receives, plus the link and date for our records."""
    hit = search(question, profile)
    content = question
    if hit:
        text = " ".join(hit["text"].split())
        content = f"Context: [Source: {hit['title']}] {text}\nQuestion: {question}"
    return {
        "messages": [{"role": "system", "content": SYSTEM},
                     {"role": "user", "content": content}],
        "source_url": hit["source_url"] if hit else None,
        "retrieved": hit["retrieved"] if hit else None,
        "distance": hit["distance"] if hit else None,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("question")
    parser.add_argument("--class-level")
    parser.add_argument("--stream")
    parser.add_argument("--state")
    parser.add_argument("--show", type=int, default=0,
                        help="list the top N matches instead (ignores cut-off)")
    args = parser.parse_args()
    profile = {"class_level": args.class_level, "stream": args.stream,
               "state": args.state}
    if args.show:
        for n, hit in enumerate(rank_chunks(args.question, profile)[:args.show], 1):
            d = hit["distance"]
            shown = "keyword only" if d is None else f"{d:.3f}"
            print(f"\n#{n}  page {hit['page']}  distance {shown}")
            print(" ".join(hit["text"].split())[:250])
        return
    out = model_input(args.question, profile)
    print(out["messages"][1]["content"])
    print(f"\n(link: {out['source_url']}, retrieved: {out['retrieved']}, "
          f"distance: {out['distance']})")


if __name__ == "__main__":
    main()
