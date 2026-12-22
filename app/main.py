"""FastAPI routes for PDF upload, chapter chat, and available diagrams."""
import hashlib
import tempfile
import uuid
from pathlib import Path

import httpx
import numpy as np
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from . import chunker, config as C, extract, images, llm, rag, store

app = FastAPI(title="AI Tutor", description="A local, chapter-grounded RAG tutor")
C.IMAGE_DIR.mkdir(parents=True, exist_ok=True)
app.mount("/static", StaticFiles(directory=str(C.STATIC_DIR)), name="static")


@app.get("/")
def home():
    return FileResponse(C.STATIC_DIR / "index.html")


@app.get("/health")
def health():
    return {"status": "ok", "models": "local Ollama", "fake_mode": C.FAKE_MODELS}


@app.post("/upload")
async def upload(file: UploadFile = File(...)):
    if not (file.filename or "").lower().endswith(".pdf"):
        raise HTTPException(400, "Please choose a PDF file.")
    content = await file.read(C.MAX_PDF_MB * 1024 * 1024 + 1)
    if len(content) > C.MAX_PDF_MB * 1024 * 1024:
        raise HTTPException(413, f"PDF is larger than the {C.MAX_PDF_MB} MB limit.")
    if not content.startswith(b"%PDF"):
        raise HTTPException(400, "The selected file is not a valid PDF.")
    temp_path = None
    try:
        with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as temp:
            temp.write(content)
            temp_path = temp.name
        pages = extract.extract_pages(temp_path)
        chunks = chunker.chunk_pages([{**p, "source": Path(file.filename).name} for p in pages])
        if not chunks:
            raise HTTPException(422, "No readable chapter text was found in this PDF.")
        vectors = []
        for start in range(0, len(chunks), 16):
            batch = chunks[start:start + 16]
            vectors.append(llm.embed(["search_document: " + chunk["text"] for chunk in batch]))
        topic_id = uuid.uuid4().hex[:12]  # Each upload gets an isolated topic, including duplicates.
        store.save(topic_id, chunks, np.vstack(vectors))
        return {"topicId": topic_id, "pages": len(pages), "chunks": len(chunks),
                "fileName": Path(file.filename).name,
                "fileHash": hashlib.sha256(content).hexdigest()[:12]}
    except HTTPException:
        raise
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    except (httpx.HTTPError, KeyError) as exc:
        raise HTTPException(503, "The local Ollama model is unavailable. Check that Ollama is running and both models are installed.") from exc
    finally:
        if temp_path:
            Path(temp_path).unlink(missing_ok=True)


class ChatRequest(BaseModel):
    topicId: str = Field(min_length=1, max_length=32)
    question: str = Field(min_length=1, max_length=C.MAX_QUESTION_CHARS)


@app.post("/chat")
def chat(body: ChatRequest):
    try:
        topic = store.load(body.topicId)
    except ValueError as exc:
        raise HTTPException(400, "Invalid topicId.") from exc
    if topic is None:
        raise HTTPException(404, "That uploaded topic was not found. Upload a chapter PDF first.")
    question = body.question.strip()
    if not question:
        raise HTTPException(422, "Question cannot be empty.")
    chunks, vectors = topic
    try:
        result = rag.answer(question, chunks, vectors)
        image_items = images.load_images()
        image_vectors = images.build_image_index(image_items) if image_items and result["grounded"] else np.empty((0, 0))
        image = images.pick_image(question, result["answer"], image_items, image_vectors, result["grounded"])
        return {"answer": result["answer"], "image": image, "sources": result["sources"],
                "debug": {"topScore": round(float(result["top_score"]), 3), "grounded": result["grounded"]}}
    except (httpx.HTTPError, KeyError, ValueError) as exc:
        raise HTTPException(503, "The local AI model could not complete this request. Check Ollama and try again.") from exc


@app.get("/images/{topic_id}")
def list_images(topic_id: str):
    try:
        topic = store.load(topic_id)
    except ValueError as exc:
        raise HTTPException(400, "Invalid topicId.") from exc
    if topic is None:
        raise HTTPException(404, "Unknown topicId.")
    return [{**item, "url": f"/static/images/{item['filename']}"} for item in images.load_images()]
