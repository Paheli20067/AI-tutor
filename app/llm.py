"""Small, local Ollama wrappers; vectors returned here are L2-normalized."""
import hashlib
import re
import httpx
import numpy as np
from . import config as C

_FAKE_DIM = 256


def _fake_embed(text: str) -> np.ndarray:
    """Deterministic offline stand-in for plumbing tests (not semantic search)."""
    vector = np.zeros(_FAKE_DIM, dtype=np.float32)
    for word in re.findall(r"[a-z0-9]+", text.lower()):
        if len(word) > 2:
            vector[int(hashlib.md5(word.encode()).hexdigest(), 16) % _FAKE_DIM] += 1
    return vector


def embed(texts: list[str]) -> np.ndarray:
    if not texts:
        return np.empty((0, _FAKE_DIM), dtype=np.float32)
    if C.FAKE_MODELS:
        matrix = np.stack([_fake_embed(text) for text in texts])
    else:
        with httpx.Client(timeout=120) as client:
            response = client.post(f"{C.OLLAMA_URL}/api/embed",
                                   json={"model": C.EMBED_MODEL, "input": texts})
            response.raise_for_status()
        matrix = np.asarray(response.json()["embeddings"], dtype=np.float32)
    if matrix.ndim != 2 or matrix.shape[0] != len(texts):
        raise ValueError("Ollama returned embeddings with an unexpected shape")
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms[norms == 0] = 1
    return matrix / norms


def chat(system: str, user: str) -> str:
    if C.FAKE_MODELS:
        return "Offline fake-model mode is enabled; no generated answer is available."
    with httpx.Client(timeout=180) as client:
        response = client.post(f"{C.OLLAMA_URL}/api/chat", json={
            "model": C.CHAT_MODEL, "stream": False,
            "options": {"temperature": 0.1, "num_ctx": 4096},
            "messages": [{"role": "system", "content": system},
                         {"role": "user", "content": user}],
        })
        response.raise_for_status()
    return response.json()["message"]["content"].strip()
