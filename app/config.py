"""Central settings, overridable with environment variables."""
import os
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
OLLAMA_URL = os.getenv("OLLAMA_URL", "http://127.0.0.1:11434").rstrip("/")
EMBED_MODEL = os.getenv("EMBED_MODEL", "nomic-embed-text")
CHAT_MODEL = os.getenv("CHAT_MODEL", "llama3.2:3b")
FAKE_MODELS = os.getenv("FAKE_MODELS", "0") == "1"
CHUNK_WORDS = int(os.getenv("CHUNK_WORDS", "140"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "30"))
TOP_K = int(os.getenv("TOP_K", "4"))
MIN_SIM = float(os.getenv("MIN_SIM", "0.608"))
IMG_MIN_SIM = float(os.getenv("IMG_MIN_SIM", "0.50"))
MAX_PDF_MB = int(os.getenv("MAX_PDF_MB", "20"))
MAX_QUESTION_CHARS = int(os.getenv("MAX_QUESTION_CHARS", "500"))
DATA_DIR = Path(os.getenv("DATA_DIR", str(ROOT_DIR / "data"))).expanduser()
IMAGE_METADATA = Path(os.getenv("IMAGE_METADATA", str(ROOT_DIR / "data" / "images.json")))
STATIC_DIR = ROOT_DIR / "static"
IMAGE_DIR = STATIC_DIR / "images"
