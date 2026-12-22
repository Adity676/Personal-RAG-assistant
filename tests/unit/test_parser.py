"""Unit tests for section building from per-page markdown."""

from __future__ import annotations

from grounded_rag.ingestion.parser import build_sections


def test_section_paths_and_levels() -> None:
    pages = [
        (1, "# Title Page\n\nIntro text.\n"),
        (
            2,
            "## 1 Introduction\n\nBody of intro.\n\n### 1.1 Background\n\nBackground details.\n\n"
            "## 2 Methods\n\nMethod content.\n",
        ),
    ]
    sections = build_sections(pages, "doc1", "doc.pdf")
    paths = [s.section_path for s in sections]
    assert paths == [
        "Title Page",
        "1 Introduction",
        "1 Introduction > 1.1 Background",
        "2 Methods",
    ]
    # the nested section lives on page 2
    bg = next(s for s in sections if s.section_path.endswith("1.1 Background"))
    assert bg.page == 2
    assert "Background details." in bg.text


def test_heading_markup_cleaned_and_numbered_level() -> None:
    pages = [
        (1, "### 3.1 Zero Trust <mark>Architecture</mark>\n\nContent.\n\n## 3.2 Tokens\n\nMore.\n"),
    ]
    sections = build_sections(pages, "doc1", "doc.pdf")
    # "3.1" -> level 2, "3.2" -> level 2, so both are siblings under no parent
    assert sections[0].section_path == "3.1 Zero Trust Architecture"
    assert sections[1].section_path == "3.2 Tokens"
    assert "<mark>" not in sections[0].section_path
    assert "**" not in sections[0].section_path
