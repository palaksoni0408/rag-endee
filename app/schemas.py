from pydantic import BaseModel
from typing import Any, Dict, List, Optional


class IngestRequest(BaseModel):
    path: str
    source: Optional[str] = "local"
    metadata: Optional[Dict[str, Any]] = None


class SearchRequest(BaseModel):
    query: str
    top_k: int = 5


class ChunkResult(BaseModel):
    doc_id: str
    chunk_id: int
    text: str
    metadata: Optional[Dict[str, Any]] = None
    score: Optional[float] = None


class SearchResponse(BaseModel):
    query: str
    results: List[ChunkResult]
