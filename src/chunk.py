"""
chunking_page.py - page-based chunking of the parser output JSON.

Self-contained: no imports from the rest of the project, so integrating it only
needs a call to `chunk_parsed_json(parsed)`.

Rules
-----
* Every chunk belongs to exactly ONE page (chunks never cross a page boundary).
* A page whose text fits in MAX_TOKENS is one chunk.
* A larger page is split inside that page only (by region, sentence, or table row).
* PAGE_HEADER / PAGE_FOOTER regions are ignored.

Usage
-----
    from .chunking_page import chunk_parsed_json
    result = chunk_parsed_json(parsed_json)          # parsed_json: dict from the parser
"""
from __future__ import annotations

import hashlib
import json
import re
import sys
from typing import Any

MAX_TOKENS = 600
HEADINGS = {"TITLE", "SECTION_HEADER"}
SKIP_TYPES = {"PAGE_HEADER", "PAGE_FOOTER"}


def count_tokens(text: str) -> int:
    return len(text) // 4 + 1                 


def _units(extracted: dict) -> list[tuple[int, str, str]]:
    units = []
    for page in extracted["pages"]:
        for r in sorted(page["regions"], key=lambda r: r["reading_order"]):
            text = (r.get("content") or "").strip()
            if text and r["type"] not in SKIP_TYPES:
                units.append((page["page_number"], r["type"], text))
    return units


def _split_text(text: str) -> list[str]:
    pieces = []
    for sentence in re.split(r"(?<=[.!?])\s+", text):
        if count_tokens(sentence) <= MAX_TOKENS:
            pieces.append(sentence)
        else:
            pieces += _pack(sentence.split())
    return _pack(pieces)


def _pack(parts: list[str]) -> list[str]:
    out, cur = [], ""
    for p in parts:
        if cur and count_tokens(f"{cur} {p}") > MAX_TOKENS:
            out.append(cur)
            cur = p
        else:
            cur = f"{cur} {p}".strip()
    return out + [cur] if cur else out


def _split_table(text: str) -> list[str]:
    lines = text.split("\n")
    has_header = len(lines) > 2 and re.fullmatch(r"[\s|:\-]+", lines[1]) is not None
    head, rows = ("\n".join(lines[:2]), lines[2:]) if has_header else ("", lines)
    join = lambda body: "\n".join(filter(None, [head, *body]))
    parts, cur = [], []
    for row in rows:
        if cur and count_tokens(join(cur + [row])) > MAX_TOKENS:
            parts.append(join(cur))
            cur = [row]
        else:
            cur.append(row)
    return parts + [join(cur)]


def _group_by_page(units: list[tuple[int, str, str]]) -> dict[int, list[tuple[str, str]]]:
    """Group (page, region_type, text) units by page number, in page order."""
    pages: dict[int, list[tuple[str, str]]] = {}
    for page, rtype, text in units:
        pages.setdefault(page, []).append((rtype, text))
    return dict(sorted(pages.items()))


def _kind(rtypes: list[str]) -> str:
    if all(t == "TABLE" for t in rtypes):
        return "table"
    if all(t == "LIST_ITEM" for t in rtypes):
        return "list"
    return "text"


def _chunk_page(page: int, items: list[tuple[str, str]], heading: str | None):
    """
    Turn ONE page into one or more pieces. A piece never leaves its page.
    Returns (pieces, heading_in_effect_at_end_of_page).
    """
    def piece(text, kind, head):
        return {"text": text, "page_number": page, "type": kind, "heading": head}

    page_text = "\n\n".join(t for _, t in items)

    # 1) Page fits -> the whole page is one chunk.
    if count_tokens(page_text) <= MAX_TOKENS:
        first_heading = next((t for r, t in items if r in HEADINGS), None)
        head = items[0][1] if items[0][0] in HEADINGS else (heading or first_heading)
        last_heading = next((t for r, t in reversed(items) if r in HEADINGS), heading)
        return [piece(page_text, _kind([r for r, _ in items]), head)], last_heading

    # 2) Page too big -> split INSIDE the page at region boundaries.
    pieces: list[dict] = []
    buf: list[tuple[str, str]] = []
    current = start_head = heading

    def flush():
        nonlocal start_head
        if buf:
            pieces.append(piece("\n\n".join(t for _, t in buf), _kind([r for r, _ in buf]), start_head))
            buf.clear()

    for rtype, text in items:
        if rtype == "TABLE":
            flush()
            for part in _split_table(text):
                pieces.append(piece(part, "table", current))
            continue
        if rtype in HEADINGS:
            current = text
        paras = _split_text(text) if count_tokens(text) > MAX_TOKENS else [text]
        for para in paras:
            heading_only = bool(buf) and all(r in HEADINGS for r, _ in buf)
            if buf and not heading_only and count_tokens("\n\n".join([t for _, t in buf] + [para])) > MAX_TOKENS:
                flush()   # (a lone heading is never flushed by itself)
            if not buf:
                start_head = current
            buf.append((rtype, para))
    flush()
    return pieces, current

def chunk_parsed_json(parsed: dict[str, Any], metadata: dict[str, Any] | None = None) -> dict[str, Any]:
    """
    Chunk the parser output JSON page by page and return the final chunking JSON:

        {
          "total_chunks": int,
          "filename": str | None,
          "attachment_sha256": str | None,
          "chunks": [
            {"page_number", "chunk_id", "chunk_index", "chunk_type", "section_heading",
             "text", "thread_id", "message_id", "token_count"}, ...
          ]
        }

    `filename`, `attachment_sha256`, `thread_id` and `message_id` are taken from
    `metadata` if given, else from parsed["chunk_metadata"] (added by the pipeline),
    else filename falls back to parsed["source_name"] and the rest are None.

    Raises ValueError if `parsed` is not parser output.
    """
    if not isinstance(parsed, dict) or not isinstance(parsed.get("pages"), list):
        raise ValueError("Input must be parser output: a dict with a 'pages' list")

    meta = {**(parsed.get("chunk_metadata") or {}), **(metadata or {})}
    filename = meta.get("filename") or parsed.get("source_name")
    sha = meta.get("attachment_sha256")
    email_uuid = meta.get("email_uuid") or parsed.get("email_uuid")
    pdf_uuid = meta.get("pdf_uuid") or parsed.get("pdf_uuid") or parsed.get("parse_uuid")

    try:
        units = _units(parsed)
        pieces: list[dict] = []
        heading = None
        for page, items in _group_by_page(units).items():
            page_pieces, heading = _chunk_page(page, items, heading)
            pieces.extend(page_pieces)
    except (KeyError, TypeError, AttributeError) as error:
        raise ValueError(f"Input doesn't look like parser output: {type(error).__name__}: {error}") from error

    chunks = [
        {
            "page_number": p["page_number"],
            "chunk_id": hashlib.sha256(f"{sha}:{i}:{p['text']}".encode()).hexdigest()[:16],
            "chunk_index": i,
            "chunk_type": p["type"],
            "section_heading": p["heading"],
            "text": p["text"],
            "thread_id": meta.get("thread_id"),
            "message_id": meta.get("message_id"),
            "email_uuid": email_uuid,
            "pdf_uuid": pdf_uuid,
            "token_count": count_tokens(p["text"]),
        }
        for i, p in enumerate(pieces)
    ]
    return {
        "total_chunks": len(chunks),
        "filename": filename,
        "attachment_sha256": sha,
        "email_uuid": email_uuid,
        "pdf_uuid": pdf_uuid,
        "chunks": chunks,
    }


if __name__ == "__main__":
    with open(sys.argv[1], encoding="utf-8") as f:
        print(json.dumps(chunk_parsed_json(json.load(f)), indent=2, ensure_ascii=False))
