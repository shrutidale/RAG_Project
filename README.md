# Beginner RAG Project

A small local Retrieval-Augmented Generation (RAG) application.

## Stack
- FastAPI: REST API
- Sentence Transformers (`all-MiniLM-L6-v2`): embeddings
- ChromaDB: persistent vector database
- Ollama (`llama3.2`): local language model
- Uvicorn: ASGI server

## 1. Requirements
- Python 3.10 or newer
- Ollama installed: https://ollama.com/download

## 2. Create and activate a virtual environment (Windows PowerShell)
```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
```

If PowerShell blocks activation, use Command Prompt:
```bat
venv\Scripts\activate.bat
```

## 3. Install Python packages
```bash
pip install -r requirements.txt
```

## 4. Download the Ollama model
In a terminal:
```bash
ollama pull llama3.2
```
Make sure the Ollama application/service is running.

## 5. Configure (optional)
Copy `.env.example` to `.env` and adjust values if needed.

## 6. Start the API
From the project root:
```bash
uvicorn app.main:app --reload
```

Open Swagger UI at http://127.0.0.1:8000/docs

## 7. Ingest the sample document
POST `/ingest`:
```json
{
  "file_name": "python_notes.txt"
}
```

## 8. Ask a question
POST `/ask`:
```json
{
  "question": "What is FastAPI?"
}
```

The answer includes source filenames and the retrieved chunks to help you see
what context was passed to the language model.

## How the pipeline works
1. `/ingest` reads a TXT document.
2. `chunking.py` splits it into overlapping text chunks.
3. `embedding.py` converts each chunk into a vector.
4. `vector_store.py` saves the text, vector, and metadata in ChromaDB.
5. `/ask` embeds the question and retrieves the nearest chunks.
6. `rag_service.py` sends the retrieved context and question to Ollama.
7. FastAPI returns the answer and source information.

## Notes
- The first startup downloads the embedding model and may take time.
- This starter project supports TXT files only.
- Re-ingesting the same file currently adds another set of chunks. For a
  production application, add document-level replacement/deletion and deduplication.
- Do not expose this demo API publicly without authentication, upload validation,
  rate limits, and stronger error handling.

## Evaluation matrix

Provide a dynamic JSON or CSV dataset at runtime. JSON cases should contain:

- `question`: the question sent to the RAG application;
- `expected_answer`: the reference answer;
- `required_keywords`: important answer terms used for deterministic answer checking;
- `relevant_chunks`: source and chunk-index pairs considered relevant.

Run retrieval-only evaluation:

```powershell
python evaluation/evaluation_matrix.py --dataset <path-to-cases.json> --retrieval-only
```

Run retrieval and answer evaluation (Ollama must be running):

```powershell
python evaluation/evaluation_matrix.py --dataset <path-to-cases.json>
```

Use `--k` to override the configured top-K value. JSON or CSV output is optional;
use `--json-output` and/or `--csv-output` only when reports are needed.
