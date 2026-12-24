from pathlib import Path
import fitz

def load_document(file_path: str | Path) -> str:
    path = Path(file_path)
    if path.suffix.lower() != ".txt":
        raise ValueError("This starter project currently supports .txt files only.")

    text = path.read_text(encoding="utf-8")
    if not text.strip():
        raise ValueError(f"The document is empty: {path.name}")
    return text


def extract_pdf_text(pdf_bytes:bytes)-> str:
    text=[]
    with fitz.open(stream=pdf_bytes,filetype="pdf")as pdf:
        for page_number , page in enumerate(pdf,start=1):
            page_text= page.get_text()
            if page_text.strip():
                text.append(page_text)
    extracted_text="\n\n".join(text)
    if not extracted_text.strip():
        raise ValueError("No readable text found in PDF")
    return extracted_text