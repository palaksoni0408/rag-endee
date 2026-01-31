from typing import List


def chunk_text(text: str, chunk_size_chars: int = 2500, overlap_chars: int = 500) -> List[str]:
    if not text:
        return []
    chunks = []
    start = 0
    length = len(text)
    while start < length:
        end = start + chunk_size_chars
        chunk = text[start:end]
        chunks.append(chunk.strip())
        start = end - overlap_chars
        if start < 0:
            start = 0
    return chunks
