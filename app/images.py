"""Image retrieval from explicit metadata; nonexistent files are never returned."""
import json
import re
from pathlib import Path
import numpy as np
from . import config as C, llm


def load_images(metadata_path: Path | None = None) -> list[dict]:
    path = metadata_path or C.IMAGE_METADATA
    try:
        items = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return []
    if not isinstance(items, list):
        raise ValueError("Image metadata must be a JSON list")
    valid = []
    for item in items:
        if not isinstance(item, dict) or not item.get("filename"):
            continue
        if not (C.IMAGE_DIR / Path(str(item["filename"])).name).is_file():
            continue
        valid.append({**item, "filename": Path(str(item["filename"])).name})
    return valid


def _description(item: dict) -> str:
    keywords = item.get("keywords", item.get("related_topics", []))
    return " ".join(str(x) for x in [item.get("title", ""), item.get("description", ""),
                                    " ".join(keywords) if isinstance(keywords, list) else keywords])


def build_image_index(items: list[dict]) -> np.ndarray:
    if not items:
        return np.empty((0, 0), dtype=np.float32)
    return llm.embed(["search_document: " + _description(item) for item in items])


def pick_image(question: str, answer: str, items: list[dict], vectors: np.ndarray,
               grounded: bool = True) -> dict | None:
    if not grounded or not items or vectors.size == 0:
        return None
    query = llm.embed(["search_query: " + question + " " + answer])[0]
    scores = vectors @ query
    # Require at least one image-specific concept in the student's question.
    # Common words such as "sound", "air", and "wave" alone must not trigger a diagram.
    generic = {"sound", "air", "wave", "waves", "vibration", "vibrations", "chapter", "image"}
    question_terms = set(re.findall(r"[a-z0-9]+", question.lower()))
    eligible = []
    for i, item in enumerate(items):
        keywords = item.get("keywords", item.get("related_topics", []))
        if isinstance(keywords, str):
            keywords = [keywords]
        concepts = set(re.findall(r"[a-z0-9]+", " ".join(map(str, keywords)).lower())) - generic
        # Also treat useful word variants as the same concept.
        expanded = concepts | {term[:-1] for term in concepts if term.endswith("s")}
        if question_terms & expanded:
            eligible.append(i)
    if not eligible:
        return None
    index = max(eligible, key=lambda i: float(scores[i]))
    if float(scores[index]) < C.IMG_MIN_SIM:
        return None
    item = items[index]
    if not (C.IMAGE_DIR / Path(str(item.get("filename", ""))).name).is_file():
        return None
    return {**item, "url": f"/static/images/{item['filename']}", "score": round(float(scores[index]), 3)}
