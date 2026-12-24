"""Convert one PDF to clean text, tagged with its source URL and date.

Usage:
    python scraping/clean_pdf.py data/raw/file.pdf --url https://...
"""
import argparse
from datetime import date
from pathlib import Path

import pdfplumber


def clean_lines(text):
    """Collapse repeated spaces and drop empty lines."""
    lines = (" ".join(line.split()) for line in text.splitlines())
    return "\n".join(line for line in lines if line)


def table_to_rows(table):
    """Turn a table into 'Column: value; Column: value' lines.

    The first row is treated as the header.
    """
    cells = [[" ".join((c or "").split()) for c in row] for row in table]
    if len(cells) < 2:
        return [" | ".join(row) for row in cells]
    header, *body = cells
    rows = []
    for row in body:
        parts = [f"{h}: {v}" if h else v for h, v in zip(header, row) if v]
        if parts:
            rows.append("; ".join(parts))
    return rows


def outside(boxes):
    """Keep everything except characters that sit inside a table."""
    def keep(obj):
        if obj["object_type"] != "char":
            return True
        x = (obj["x0"] + obj["x1"]) / 2
        y = (obj["top"] + obj["bottom"]) / 2
        return not any(x0 <= x <= x1 and top <= y <= bottom
                       for x0, top, x1, bottom in boxes)
    return keep


def convert(pdf_path, url, retrieved, out_dir):
    out = [f"source_url: {url}", f"retrieved: {retrieved}",
           f"file: {pdf_path.name}", "---"]
    empty_pages = []

    with pdfplumber.open(pdf_path) as pdf:
        for number, page in enumerate(pdf.pages, start=1):
            tables = page.find_tables()
            boxes = [t.bbox for t in tables]
            # (distance from the top, text), so tables stay under their heading
            blocks = [(line["top"], clean_lines(line["text"]))
                      for line in page.filter(outside(boxes)).extract_text_lines()]
            blocks += [(t.bbox[1], "\n".join(table_to_rows(t.extract())))
                       for t in tables]
            text = "\n".join(x for _, x in sorted(blocks, key=lambda b: b[0]) if x)

            if not text:
                empty_pages.append(number)
                continue
            out.append(f"\n[page {number}]")
            out.append(text)

    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{pdf_path.stem}.txt"
    out_path.write_text("\n".join(out) + "\n", encoding="utf-8")
    return out_path, empty_pages


def main():
    parser = argparse.ArgumentParser(description="PDF to tagged clean text")
    parser.add_argument("pdf", type=Path)
    parser.add_argument("--url", required=True, help="where it was downloaded from")
    parser.add_argument("--date", default=date.today().isoformat(),
                        help="download date, YYYY-MM-DD (default: today)")
    parser.add_argument("--out", type=Path, default=Path("data/processed"))
    args = parser.parse_args()

    out_path, empty = convert(args.pdf, args.url, args.date, args.out)
    print(f"Saved {out_path}")
    if empty:
        print(f"No text found on pages {empty}: possibly scanned, needs OCR")


if __name__ == "__main__":
    main()