from pathlib import Path
from typing import List

from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel
from dotenv import load_dotenv

from app.rag import RAGEngine

load_dotenv()

app = FastAPI(
    title="AI Research Assistant",
    version="1.0.0"
)

engine = RAGEngine()


class ChatRequest(BaseModel):
    question: str


@app.get("/", response_class=HTMLResponse)
def home():
    return Path("app/static/index.html").read_text(encoding="utf-8")


@app.post("/upload")
async def upload(files: List[UploadFile] = File(...)):
    results = []

    for file in files:
        if not file.filename or not file.filename.lower().endswith(".txt"):
            raise HTTPException(
                status_code=400,
                detail="For this demo, upload .txt research notes."
            )

        text = (await file.read()).decode(
            "utf-8",
            errors="ignore"
        )

        if text.strip():
            chunks = engine.add_document(
                file.filename,
                text
            )

            results.append({
                "file": file.filename,
                "chunks_added": chunks
            })

    return {
        "documents": results
    }


@app.post("/chat")
def chat(request: ChatRequest):
    if not request.question.strip():
        raise HTTPException(
            status_code=400,
            detail="Question cannot be empty."
        )

    return engine.answer(request.question)


@app.get("/health")
def health():
    return {
        "status": "ok",
        "documents": engine.document_count()
    }
