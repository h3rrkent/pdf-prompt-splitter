import os
import fitz  # PyMuPDF
from PIL import Image


def render_pdf_pages(pdf_path: str, dpi: int = 200) -> list[dict]:
    """Render each page of a PDF to a PIL Image.

    Returns:
        List of {"page": int, "image": PIL.Image | None, "error": str | None}

    Raises:
        FileNotFoundError: if pdf_path does not exist.
    """
    if not os.path.exists(pdf_path):
        raise FileNotFoundError(f"PDF not found: {pdf_path}")

    zoom = dpi / 72
    matrix = fitz.Matrix(zoom, zoom)
    results = []

    with fitz.open(pdf_path) as doc:
        for i, page in enumerate(doc):
            page_num = i + 1
            try:
                pix = page.get_pixmap(matrix=matrix)
                img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
                results.append({"page": page_num, "image": img, "error": None})
            except Exception as e:
                results.append({"page": page_num, "image": None, "error": str(e)})

    return results


def split_pdf(pdf_path: str, groups: list[dict]) -> dict[str, bytes]:
    """Split a PDF into sub-PDFs based on page groups.

    Args:
        pdf_path: Path to the source PDF.
        groups: List of {"group": str, "pages": [int, ...]} dicts.
                Page numbers are 1-based. Out-of-range pages are silently skipped.

    Returns:
        Dict mapping group label -> raw PDF bytes.

    Raises:
        FileNotFoundError: if pdf_path does not exist.
    """
    if not os.path.exists(pdf_path):
        raise FileNotFoundError(f"PDF not found: {pdf_path}")

    result = {}

    with fitz.open(pdf_path) as src:
        page_count = len(src)

        for group in groups:
            label = group["group"]
            pages = [p - 1 for p in group["pages"] if 1 <= p <= page_count]  # 0-based

            if not pages:
                continue

            with fitz.open() as dst:
                for idx in pages:
                    dst.insert_pdf(src, from_page=idx, to_page=idx)

                result[label] = dst.tobytes()

    return result
