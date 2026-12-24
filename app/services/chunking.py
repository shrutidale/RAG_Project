from app.core.config import CHUNK_SIZE, CHUNK_OVERLAP
from langchain_text_splitters import RecursiveCharacterTextSplitter

def split_text(text: str) -> list[str]:
    text = text.strip()
    if not text:
        return []

    chunks = []
    step = CHUNK_SIZE - CHUNK_OVERLAP
    start = 0

    while start < len(text):
        end = min(start + CHUNK_SIZE, len(text))
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end == len(text):
            break
        start += step

    return chunks


def split_pdf_text(text: str) -> list[str]:
    text = text.strip()
    if not text:
        return []

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=[
            "\n\n",  # First preference: paragraphs
            "\n",    # Then individual lines
            ". ",    # Then sentences
            " ",     # Then words
            "",      # Final fallback: split characters
        ],
        length_function=len,
        keep_separator=True,
    )

    return splitter.split_text(text)
