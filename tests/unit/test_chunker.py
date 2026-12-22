"""Unit tests for the heading-aware token chunker."""

from __future__ import annotations

from grounded_rag.ingestion.chunker import chunk_sections
from grounded_rag.models import Section


class FakeTokenizer:
    """Word-based, reversible tokenizer used to keep unit tests fast and deterministic."""

    def encode_offsets(self, text: str):
        words = text.split()
        ids = list(range(len(words)))
        offsets = []
        idx = 0
        for w in words:
            s = text.find(w, idx)
            e = s + len(w)
            offsets.append((s, e))
            idx = e
        return ids, offsets


def _section(text: str, page_marks=None, page: int = 1) -> Section:
    sec = Section(doc_id="d1", doc_name="doc.pdf", section_path="S", page=page, text=text)
    sec.page_marks = page_marks or [(0, page)]
    return sec


def test_window_never_exceeds_max_tokens() -> None:
    text = " ".join(f"w{i}" for i in range(1000))
    chunks = chunk_sections([_section(text)], FakeTokenizer(), max_tokens=400, overlap=60)
    for c in chunks:
        assert len(c.text.split()) <= 400


def test_exact_overlap() -> None:
    text = " ".join(f"w{i}" for i in range(1000))
    chunks = chunk_sections([_section(text)], FakeTokenizer(), max_tokens=400, overlap=60)
    for a, b in zip(chunks, chunks[1:]):
        a_words, b_words = a.text.split(), b.text.split()
        assert a_words[-60:] == b_words[:60]


def test_no_window_crosses_section_boundary() -> None:
    s1 = _section(" ".join(f"a{i}" for i in range(500)))
    s2 = _section(" ".join(f"b{i}" for i in range(500)))
    chunks = chunk_sections([s1, s2], FakeTokenizer(), max_tokens=200, overlap=40)
    # chunk ids encode the section index; every chunk must stay inside its section
    seen = {c.chunk_id.split(":")[1] for c in chunks}
    assert seen == {"0", "1"}
    a_chunks = [c for c in chunks if c.chunk_id.startswith("d1:0:")]
    b_chunks = [c for c in chunks if c.chunk_id.startswith("d1:1:")]
    assert a_chunks and b_chunks
    for c in a_chunks:
        assert c.text.split()[0].startswith("a")
    for c in b_chunks:
        assert c.text.split()[0].startswith("b")


def test_empty_section_skipped() -> None:
    chunks = chunk_sections(
        [_section("   "), _section("")], FakeTokenizer(), max_tokens=100, overlap=10
    )
    assert chunks == []


def test_page_tracked_per_window() -> None:
    text = " ".join(f"w{i}" for i in range(300))
    # first 100 chars on page 1, rest on page 2
    marks = [(0, 1), (len("w0 w1 "), 2)]
    chunks = chunk_sections(
        [_section(text, page_marks=marks, page=1)], FakeTokenizer(), max_tokens=80, overlap=20
    )
    # windows that start after the page-2 mark should report page 2
    assert any(c.page == 2 for c in chunks)
    assert all(c.page in (1, 2) for c in chunks)
