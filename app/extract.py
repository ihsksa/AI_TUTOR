
"""PDF -> clean text pages (handles 2-column layout, overprinted bold text, headers/footers)."""

import re
import pymupdf  # pip install pymupdf


# Lines matching these patterns are headers, footers, or page numbers.
NOISE = re.compile(
    r"^(Reprint \d{4}-\d{2}|SCIENCE|SOUND|OUND|\d{1,3})$",
    re.I
)


def _dedupe_lines(text: str) -> str:
    """Remove noise and consecutive duplicate lines."""
    out = []

    for ln in (line.strip() for line in text.splitlines()):
        if not ln or NOISE.match(ln):
            continue

        if out and ln == out[-1]:
            continue

        out.append(ln)

    return "\n".join(out)


def extract_pages(pdf_path: str):
    """
    Extract clean text from a PDF.

    Returns:
        A list of dictionaries:
        [
            {"page": 1, "text": "..."},
            {"page": 2, "text": "..."}
        ]

    Raises:
        ValueError if the PDF is invalid, empty, or scanned.
    """

    # Step 1: Open the PDF.
    try:
        doc = pymupdf.open(pdf_path)
    except Exception as e:
        raise ValueError(f"Not a valid PDF: {e}")

    if doc.page_count == 0:
        raise ValueError("PDF has no pages")

    pages = []

    # Step 2: Process each page.
    for i, page in enumerate(doc, start=1):

        mid = page.rect.width / 2

        # Get only text blocks. Ignore image blocks.
        blocks = [
            b for b in page.get_text("blocks")
            if b[6] == 0
        ]

        # Step 3: Determine reading order.
        # Read the left column first, then the right column.
        def key(b):
            col = 0 if b[0] < mid - 20 else 1
            return (col, round(b[1]), b[0])

        blocks.sort(key=key)

        # Step 4: Combine text blocks.
        text = "\n".join(b[4] for b in blocks)

        # Step 5: Remove repeated lines and unwanted headers.
        text = _dedupe_lines(text)

        if text:
            pages.append({
                "page": i,
                "text": text
            })

    # Step 6: Detect scanned PDFs with no extractable text.
    total_chars = sum(len(p["text"]) for p in pages)

    if total_chars < 200:
        raise ValueError(
            "No extractable text (scanned PDF?). OCR is not supported."
        )

    return pages
