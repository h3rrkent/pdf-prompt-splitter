import io
import os
import fitz
import pytest
from pdf import render_pdf_pages, split_pdf


@pytest.fixture
def three_page_pdf(tmp_path):
    """Creates a minimal 3-page PDF and returns the path."""
    doc = fitz.open()
    for i in range(1, 4):
        page = doc.new_page()
        page.insert_text((50, 100), f"Page {i} content", fontsize=14)
    path = str(tmp_path / "test.pdf")
    doc.save(path)
    doc.close()
    return path


def test_render_returns_three_pages(three_page_pdf):
    pages = render_pdf_pages(three_page_pdf)
    assert len(pages) == 3


def test_render_page_numbers_are_one_based(three_page_pdf):
    pages = render_pdf_pages(three_page_pdf)
    assert [p["page"] for p in pages] == [1, 2, 3]


def test_render_images_are_pil(three_page_pdf):
    from PIL import Image
    pages = render_pdf_pages(three_page_pdf)
    for p in pages:
        assert isinstance(p["image"], Image.Image)
        assert p["error"] is None


def test_render_raises_for_missing_file():
    with pytest.raises(FileNotFoundError):
        render_pdf_pages("/nonexistent/path.pdf")


def test_split_pdf_produces_correct_page_counts(three_page_pdf):
    groups = [
        {"group": "A", "pages": [1, 2]},
        {"group": "B", "pages": [3]},
    ]
    result = split_pdf(three_page_pdf, groups)
    assert set(result.keys()) == {"A", "B"}
    doc_a = fitz.open(stream=result["A"], filetype="pdf")
    doc_b = fitz.open(stream=result["B"], filetype="pdf")
    assert len(doc_a) == 2
    assert len(doc_b) == 1


def test_split_pdf_returns_bytes(three_page_pdf):
    groups = [{"group": "X", "pages": [1]}]
    result = split_pdf(three_page_pdf, groups)
    assert isinstance(result["X"], bytes)


def test_split_pdf_skips_out_of_range_pages(three_page_pdf):
    groups = [{"group": "A", "pages": [1, 99]}]  # page 99 doesn't exist
    result = split_pdf(three_page_pdf, groups)
    doc = fitz.open(stream=result["A"], filetype="pdf")
    assert len(doc) == 1  # only page 1 is valid


def test_render_page_error_produces_error_dict(tmp_path):
    """A page that fails to render should return an error dict, not raise."""
    import fitz as _fitz
    doc = _fitz.open()
    doc.new_page()
    path = str(tmp_path / "broken.pdf")
    doc.save(path)
    doc.close()

    original_get_pixmap = _fitz.Page.get_pixmap

    def _raise(self, *args, **kwargs):
        raise RuntimeError("simulated render failure")

    _fitz.Page.get_pixmap = _raise
    try:
        pages = render_pdf_pages(path)
    finally:
        _fitz.Page.get_pixmap = original_get_pixmap

    assert len(pages) == 1
    assert pages[0]["image"] is None
    assert "simulated render failure" in pages[0]["error"]
