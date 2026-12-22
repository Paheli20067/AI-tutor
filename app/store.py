"""Simple per-topic JSON plus NumPy storage, written atomically."""
import json
import re
from pathlib import Path
import numpy as np
from . import config as C

_ID = re.compile(r"^[a-f0-9]{12}$")


def _paths(topic_id: str) -> tuple[Path, Path]:
    if not _ID.fullmatch(topic_id):
        raise ValueError("Invalid topicId")
    return C.DATA_DIR / topic_id / "chunks.json", C.DATA_DIR / topic_id / "vectors.npy"


def save(topic_id: str, chunks: list[dict], vectors: np.ndarray) -> None:
    metadata, vector_path = _paths(topic_id)
    if vectors.ndim != 2 or vectors.shape[0] != len(chunks):
        raise ValueError("Each chunk must have one embedding")
    metadata.parent.mkdir(parents=True, exist_ok=True)
    meta_tmp, vec_tmp = metadata.with_suffix(".json.tmp"), vector_path.with_suffix(".npy.tmp")
    meta_tmp.write_text(json.dumps(chunks, ensure_ascii=False, indent=2), encoding="utf-8")
    with vec_tmp.open("wb") as stream:
        np.save(stream, vectors.astype(np.float32), allow_pickle=False)
    meta_tmp.replace(metadata)
    vec_tmp.replace(vector_path)


def load(topic_id: str) -> tuple[list[dict], np.ndarray] | None:
    metadata, vector_path = _paths(topic_id)
    if not metadata.is_file() or not vector_path.is_file():
        return None
    chunks = json.loads(metadata.read_text(encoding="utf-8"))
    vectors = np.load(vector_path, allow_pickle=False)
    if vectors.ndim != 2 or vectors.shape[0] != len(chunks):
        raise ValueError("Stored topic data is incomplete or corrupt")
    return chunks, vectors
