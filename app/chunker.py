"""Word-based overlapping chunks that retain source page information."""
import re
from . import config as C


def chunk_pages(pages: list[dict], chunk_words: int = C.CHUNK_WORDS,
                overlap: int = C.CHUNK_OVERLAP) -> list[dict]:
    if chunk_words < 1 or overlap < 0 or overlap >= chunk_words:
        raise ValueError("chunk_words must be positive and overlap must be smaller than chunk_words")
    result = []
    step = chunk_words - overlap
    for record in pages:
        page = int(record["page"])
        words = re.findall(r"\S+", str(record.get("text", "")))
        for start in range(0, len(words), step):
            piece = words[start:start + chunk_words]
            if not piece:
                break
            result.append({"text": " ".join(piece), "page": page,
                           "source": str(record.get("source", "uploaded PDF")),
                           "chunk_index": len(result)})
            if start + chunk_words >= len(words):
                break
    return result


def chunk_text(text: str, chunk_words: int = C.CHUNK_WORDS,
               overlap: int = C.CHUNK_OVERLAP) -> list[dict]:
    """Convenience wrapper for plain text; page markers remain in the text."""
    return chunk_pages([{"page": 1, "text": text}], chunk_words, overlap)
