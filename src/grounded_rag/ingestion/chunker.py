"""Heading-aware, token-window chunking.

Windows never cross section boundaries. Each window slices the *original* section text by the
tokenizer's character offsets (never ``decode(encode(text))``), so tables, currency and URLs
survive intact. The page of each window is resolved from the section's per-character page marks.
"""

from __future__ import annotations

from grounded_rag.models import Chunk, Section
from grounded_rag.retrieval.embedder import TokenEncoder

# Sections shorter than this are almost always running headers / page numbers that the
# parser promoted to headings; chunking them only creates junk embeddings.
MIN_SECTION_TOKENS = 8


def _page_for(marks: list[tuple[int, int]], char_offset: int) -> int | None:
    page: int | None = None
    for off, pg in marks:
        if off <= char_offset:
            page = pg
        else:
            break
    return page


def chunk_sections(
    sections: list[Section],
    tokenizer: TokenEncoder,
    max_tokens: int,
    overlap: int,
) -> list[Chunk]:
    assert 0 <= overlap < max_tokens, "overlap must satisfy 0 <= overlap < max_tokens"
    step = max_tokens - overlap
    chunks: list[Chunk] = []

    for s_idx, sec in enumerate(sections):
        ids, offsets = tokenizer.encode_offsets(sec.text)
        if len(ids) < MIN_SECTION_TOKENS:
            continue
        n = len(ids)
        w_idx = 0
        start = 0
        while start < n:
            end = min(start + max_tokens, n)
            char_start = offsets[start][0]
            char_end = offsets[end - 1][1]
            text = sec.text[char_start:char_end].strip()
            if text:
                page = _page_for(getattr(sec, "page_marks", []), char_start) or sec.page
                header = f"Document: {sec.doc_name} | Section: {sec.section_path} | Page: {page}"
                chunks.append(
                    Chunk(
                        chunk_id=f"{sec.doc_id}:{s_idx}:{w_idx}",
                        doc_id=sec.doc_id,
                        doc_name=sec.doc_name,
                        section_path=sec.section_path,
                        page=page,
                        text=text,
                        embed_text=f"{header}\n{text}",
                    )
                )
            if end >= n:
                break
            start += step
            w_idx += 1
    return chunks
