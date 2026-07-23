import os
from pypdf import PdfReader
import docx

def parse_pdf(file_path: str) -> str:
    """
    Extracts text from a PDF file.
    """
    reader = PdfReader(file_path)
    text_parts = []
    for page in reader.pages:
        text = page.extract_text()
        if text:
            text_parts.append(text)
    return "\n".join(text_parts)

def parse_docx(file_path: str) -> str:
    """
    Extracts text from a Microsoft Word (.docx) file.
    """
    doc = docx.Document(file_path)
    text_parts = []
    # Extract from paragraphs
    for para in doc.paragraphs:
        if para.text.strip():
            text_parts.append(para.text)
    # Extract from tables
    for table in doc.tables:
        for row in table.rows:
            for cell in row.cells:
                cell_text = cell.text.strip()
                if cell_text:
                    text_parts.append(cell_text)
    return "\n".join(text_parts)

def parse_txt(file_path: str) -> str:
    """
    Extracts text from a plain text (.txt) file.
    """
    with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
        return f.read()

def extract_text(file_path: str) -> str:
    """
    Detects file extension and extracts text accordingly.
    """
    _, ext = os.path.splitext(file_path.lower())
    if ext == ".pdf":
        return parse_pdf(file_path)
    elif ext == ".docx":
        return parse_docx(file_path)
    elif ext in [".txt", ".md", ".json"]:
        return parse_txt(file_path)
    else:
        raise ValueError(f"Unsupported file extension: {ext}")

def chunk_text(text: str, chunk_size: int = 500, overlap: int = 50) -> list[str]:
    """
    Splits input text into chunks of `chunk_size` words, overlapping by `overlap` words.
    """
    words = text.split()
    if not words:
        return []
        
    chunks = []
    i = 0
    while i < len(words):
        chunk_words = words[i:i + chunk_size]
        chunk = " ".join(chunk_words)
        chunks.append(chunk)
        
        # Advance index by chunk_size - overlap
        step = chunk_size - overlap
        if step <= 0:
            step = 1  # prevent infinite loop
        i += step
        
    return chunks
