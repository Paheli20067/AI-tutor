
"""PDF text extraction with page numbers and a conservative reading order."""

import re
import pymupdf

_NOISE = re.compile(r"^(?:Reprint\s+\d{4}-\d{2}|SCIENCE|SOUND|OUND|\d{1,3})$", re.I)


def extract_pages(pdf_path: str) -> list[dict[str, object]]:
    """Return readable page records; raises ValueError for invalid or scanned PDFs."""
    try:
        document = pymupdf.open(pdf_path)
    except Exception as exc:
        raise ValueError(f"Could not open this PDF: {exc}") from exc

    try:
        pages: list[dict[str, object]] = []
        for number, page in enumerate(document, start=1):
            # Grouping text blocks before sorting helps preserve the two-column
            # reading order used by the supplied Sound chapter.
            blocks = [b for b in page.get_text("blocks") if len(b) > 6 and b[6] == 0]
            midpoint = page.rect.width / 2
            blocks.sort(key=lambda b: (0 if b[0] < midpoint - 20 else 1, round(b[1]), b[0]))
            lines: list[str] = []
            for block in blocks:
                for raw in str(block[4]).splitlines():
                    line = " ".join(raw.split()).strip()
                    if not line or _NOISE.match(line):
                        continue
                    # Some PDFs paint bold labels more than once.
                    if lines and lines[-1] == line:
                        continue
                    lines.append(line)
            text = "\n".join(lines)
            if text:
                pages.append({"page": number, "text": text})
        if sum(len(str(page["text"])) for page in pages) < 200:
            raise ValueError("No readable text found. This may be a scanned PDF; OCR is not supported.")
        return pages
    finally:
        document.close()


def extract_text_from_pdf(pdf_path: str) -> str:
    """Backward-compatible text extraction interface with page markers."""
    return "\n\n".join(f"Page {p['page']}\n{p['text']}" for p in extract_pages(pdf_path))

