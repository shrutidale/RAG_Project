from pathlib import Path

from fastapi import FastAPI, HTTPException, UploadFile, File
from ollama import ResponseError

from app.core.config import DATA_DIR
from app.schemas.request import AskRequest, IngestRequest
from app.services.rag_service import rag_service

app = FastAPI(
    title="My First RAG Application",
    description="A beginner RAG API using FastAPI, ChromaDB, Sentence Transformers and Ollama.",
    version="1.0.0",
)

MAX_FILE_SIZE = 10 * 1024 * 1024  # 10 MB

@app.get("/")
def home():
    return {"message": "Welcome to my RAG application"}

@app.post("/ingest")
def ingest_document(request: IngestRequest):
    # Accept only a simple filename, not a path supplied by the caller.
    filename = Path(request.file_name).name
    if filename != request.file_name or not filename.lower().endswith(".txt"):
        raise HTTPException(status_code=400, detail="Provide a .txt filename located in the data folder.")

    file_path = (DATA_DIR / filename).resolve()
    if file_path.parent != DATA_DIR.resolve():
        raise HTTPException(status_code=400, detail="Invalid file path.")
    if not file_path.is_file():
        raise HTTPException(status_code=404, detail=f"File '{filename}' was not found in the data folder.")

    try:
        return rag_service.ingest_document(str(file_path))
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Ingestion failed: {exc}") from exc


@app.post("/ingest_pdf")
async def ingest_pdf(file: UploadFile= File(...)):
    if not file.filename:
        raise HTTPException(status_code=400, detail="Filename is required.")

    if Path(file.filename).suffix != ".pdf":
        raise HTTPException(status_code=400, detail="Only PDF fiels are allowed.")
    try:
        pdf_bytes= await file.read(MAX_FILE_SIZE +1)
        if len(pdf_bytes) > MAX_FILE_SIZE:
            raise HTTPException(
                status_code=413,
                detail="PDF size cannot exceed 10 MB"
            )
        if not pdf_bytes.startswith(b"%PDF-"):
            raise HTTPException(
                status_code=400,
                detail="Invalid PDF file"
            )
        result = rag_service.ingest_pdf(
            pdf_bytes=pdf_bytes,
            filename=Path(file.filename).name
        )

        return result
    except HTTPException:
        raise

    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"PDF processing failed: {str(e)}"
        )

    finally:
        await file.close()




@app.post("/ask")
def ask_question(request: AskRequest):
    try:
        return rag_service.ask_question(request.question)
    except ResponseError as exc:
        raise HTTPException(
            status_code=503,
            detail=f"Ollama error. Check that Ollama is running and model '{exc}' is available.",
        ) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Question answering failed: {exc}") from exc
