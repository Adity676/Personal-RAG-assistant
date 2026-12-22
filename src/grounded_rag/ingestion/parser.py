"""PDF -> per-page Markdown -> Sections.

A heading stack tracks the current section path. We clean inline markup (``**bold**``,
``<mark>``) and, crucially, derive heading *level* from any numeric section prefix
(``3.1`` -> level 2, ``3.1.1`` -> level 3) because pymupdf4llm emits the same ``#`` depth
for both. Per-line page marks let the chunker assign the correct page to each window.
"""

from __future__ import annotations

import re

from grounded_rag.models import Section

_HEADING = re.compile(r"^(#{1,6})\s+(.+)$")
_INLINE = re.compile(r"</?mark>", re.IGNORECASE)
_BOLD = re.compile(r"\*\*")
_NUM = re.compile(r"^(\d+(?:\.\d+){0,5})\b")


def parse_pdf_pages(path: str) -> list[tuple[int, str]]:
    """Return ``[(1-based page number, markdown text), ...]`` for each page."""
    import pymupdf4llm

    chunks = pymupdf4llm.to_markdown(
        path, page_chunks=True, header=False, footer=False, show_progress=False
    )
    pages: list[tuple[int, str]] = []
    for c in chunks:
        meta = (c.get("metadata") or {}) if isinstance(c, dict) else {}
        page = meta.get("page_number") or meta.get("page") or 1
        text = c.get("text", "") if isinstance(c, dict) else ""
        pages.append((int(page), text))
    return pages


def _clean_heading(raw: str) -> str:
    t = _INLINE.sub("", raw)
    t = _BOLD.sub("", t)
    return re.sub(r"\s+", " ", t).strip()


def _heading_level(hash_level: int, title: str) -> int:
    m = _NUM.match(title)
    if m:
        return m.group(1).count(".") + 1
    return hash_level


def build_sections(pages: list[tuple[int, str]], doc_id: str, doc_name: str) -> list[Section]:
    stack: list[tuple[int, str]] = []
    sections: list[Section] = []
    buf: list[str] = []
    buf_page: int | None = None
    marks: list[tuple[int, int]] = []
    offset = 0

    def flush() -> None:
        nonlocal buf, buf_page, marks, offset
        text = "\n".join(buf).strip()
        if text:
            path = " > ".join(t for _, t in stack) or "Document"
            sec = Section(
                doc_id=doc_id,
                doc_name=doc_name,
                section_path=path,
                page=buf_page or 1,
                text=text,
            )
            sec.page_marks = marks
            sections.append(sec)
        buf, buf_page, marks, offset = [], None, [], 0

    for page_no, md in pages:
        for line in md.splitlines():
            m = _HEADING.match(line)
            if m:
                flush()
                title = _clean_heading(m.group(2))
                level = _heading_level(len(m.group(1)), title)
                while stack and stack[-1][0] >= level:
                    stack.pop()
                stack.append((level, title))
                buf, buf_page = [], page_no
                # Keep the (cleaned) heading as the first line of the section text so
                # chunks read standalone; the raw "## **Title**" line would leak markup.
                buf.append(title)
                marks.append((offset, page_no))
                offset += len(title) + 1
            else:
                if buf_page is None:
                    buf_page = page_no
                buf.append(line)
                marks.append((offset, page_no))
                offset += len(line) + 1
    flush()
    return sections
