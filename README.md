# RAG Evaluation for Career Guidance

A career guidance assistant for Indian students that answers from official sources and names them.

## Status (24 Dec 2026)

| Part | State |
|---|---|
| PDF cleaning, chunking, indexing, search | Working |
| Documents indexed | CUET and NEET bulletins (2026) |
| Model (`model/`) | Practice fine-tune on 50 examples |
| Search connected to the model | Not yet |
| Web page cleaner, website, evaluation | Not yet |

## Setup (Windows PowerShell, from the repo root)

```powershell
py -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python rag/build_index.py
```

The first build downloads an embedding model (about 80 MB). If it times out, download
<https://chroma-onnx-models.s3.amazonaws.com/all-MiniLM-L6-v2/onnx.tar.gz> in a browser, move it
(without unzipping) to `%USERPROFILE%\.cache\chroma\onnx_models\all-MiniLM-L6-v2\` and build again.

## Try it

```powershell
python rag/search.py "What is the eligibility for NEET?" --class-level 12 --stream science
python rag/search.py "What is CUET?" --class-level 12 --show 5   # top 5 matches, no cut-off
python evaluation/check_retrieval.py                             # fixed test questions
```

## Using search with the model

Add `rag/` to the Python path and run from the repo root:

```python
import sys
sys.path.insert(0, "rag")
from search import model_input

out = model_input("What is CUET?", {"class_level": "12"})
out["messages"]    # system + user message, ready for the chat template
out["source_url"]  # None when nothing relevant was found
```

When nothing relevant is found, the user message is only the question.

## Adding a document

1. Put the PDF in `data/raw/` (not uploaded to Git).
2. Convert it:
   `python scraping/clean_pdf.py data/raw/name.pdf --url "LINK"`
3. Add a row to `data/sources.csv`: `file,title,class_level,stream,state`.
   Use `all` when it applies to everyone. `class_level` takes one class, a range (`9 to 10`),
   a list (`9;12`) or `college`; `stream` takes `science`, `commerce`, `humanities` or a list
   (`science;commerce`). Scholarship documents need `Scholarship` in the title. For an exam document, put the exam's short name
   in the title (for example `NTA - NEET information bulletin`), because search relies on it.
4. Run `python rag/build_index.py`.

## How search works

Clean → Chunk (about 150 words) → Embed (MiniLM, ChromaDB) → Search (vector + BM25) → Best chunk

- Filtered by class, stream and state.
- If a question names an exam, only that exam's document is searched.
- Weak matches are dropped (`MAX_DISTANCE` and `MAX_DISTANCE_IN_DOC` in `rag/search.py`).

## Known limits

- The CUET application fee question returns the wrong section.
- NEET eligibility returns the age rules, not the subject requirements.
- The distance limits are initial guesses.
- The bulletins are for 2026, so their dates have passed.
- Text inside images is not read.

## Folders

| Folder | Contents |
|---|---|
| `data/` | Cleaned text, source list, training and test data |
| `scraping/` | Document cleaning |
| `rag/` | Indexing and search |
| `model/` | Fine-tuning notebooks |
| `evaluation/` | Retrieval checks |
| `app/`, `docs/` | Website and report (to come) |

Never commit `.env` or API keys.