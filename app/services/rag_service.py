import ollama

from app.core.config import LLM_MODEL, OLLAMA_HOST
from app.services.chunking import split_pdf_text, split_text
from app.services.document_loader import extract_pdf_text, load_document
from app.services.vector_store import vector_store

ollama_client = ollama.Client(host=OLLAMA_HOST)


class RAGService:
    def ingest_document(self, file_path: str) -> dict:
        text = load_document(file_path)
        chunks = split_text(text)
        count = vector_store.add_documents(chunks, source=file_path)
        return {
            "message": "Document ingested successfully",
            "total_chunks": count,
            "source": file_path,
        }

    def ingest_pdf(self, pdf_bytes:bytes, filename:str):
        text = extract_pdf_text(pdf_bytes)
        chunks =  split_pdf_text(text)
        count = vector_store.add_documents(chunks, source=filename)
        return{
            "message":"PDF uploaded and processed successfully",
            "filename":filename,
            "total_chunks":count
        }


    def ask_question(self, question: str) -> dict:
        retrieved_chunks = vector_store.search(question)

        if not retrieved_chunks:
            return {
                "answer": "I could not find any indexed documents. Ingest a document first."
            }

        context_parts = []
        for item in retrieved_chunks:
            context_parts.append(
                f"[Source: {item['source']}, chunk: {item['chunk_index']}]\n{item['content']}"
            )
        context = "\n\n---\n\n".join(context_parts)

        system_prompt = """You are a helpful question-answering assistant.

Use the provided context as the primary source of truth.
You may use general knowledge only to explain or rephrase information that is
supported by the context. Do not add unsupported facts or assumptions.
If the question cannot be answered using information supported by the context,
say: "I don't know based on the provided documents."
Never hallucinate or invent information. Give a clear and concise answer."""

        user_prompt = f"""CONTEXT:
{context}

QUESTION:
{question}"""

        response = ollama_client.chat(
            model=LLM_MODEL,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        )

        return {
            "answer": response["message"]["content"],
            "sources": [
                {
                    "source": item["source"],
                    "chunk_index": item["chunk_index"],
                    "distance": item["distance"],
                }
                for item in retrieved_chunks
            ],
        }

rag_service = RAGService()
