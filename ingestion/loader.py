import os
from typing import Dict, List
import pdfplumber
from ingestion.chunker import chunk_text
from embeddings.embedder import Embedder
from vector_store.endee_client import client as endee_client


def load_text_file(path: str) -> str:
    with open(path, "r", encoding="utf-8") as f:
        return f.read()


def load_pdf(path: str) -> str:
    texts = []
    with pdfplumber.open(path) as pdf:
        for page in pdf.pages:
            texts.append(page.extract_text() or "")
    return "\n".join(texts)


def load_and_chunk_document(path: str, source: str = "local", metadata: Dict = None) -> List[Dict]:
    if path.lower().endswith(".pdf"):
        text = load_pdf(path)
    else:
        text = load_text_file(path)

    doc_id = os.path.splitext(os.path.basename(path))[0]
    chunks = chunk_text(text, chunk_size_chars=2500, overlap_chars=500)
    records = []
    for i, c in enumerate(chunks):
        rec = {
            "doc_id": doc_id,
            "chunk_id": i,
            "text": c,
            "metadata": {"source": source, **(metadata or {})},
        }
        records.append(rec)

    # Embed and push to vector store
    if records:
        embedder = Embedder()
        texts = [r["text"] for r in records]
        vectors = embedder.encode(texts, batch_size=32)
        endee_client.upsert(vectors, records)

    return records
