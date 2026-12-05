"""Tests for src/build_memo.py."""

from src.build_memo import inline, main


def test_inline_makes_bold_and_code_and_escapes():
    text = inline("**bold** and `code` with a < b & c")
    assert "<b>bold</b>" in text
    assert '<font face="Courier">code</font>' in text
    assert "&lt; b &amp; c" in text


def test_memo_pdf_is_exactly_2_pages(tmp_path):
    pdf_path = str(tmp_path / "memo.pdf")
    assert main(pdf_path) == 2
