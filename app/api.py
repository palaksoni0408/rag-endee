from fastapi import APIRouter, BackgroundTasks
from app.schemas import IngestRequest, SearchRequest, SearchResponse
from ingestion.loader import load_and_chunk_document
from embeddings.embedder import Embedder
from retrieval.search import Retriever

router = APIRouter()

embedder = Embedder()
retriever = Retriever(embedder=embedder)


@router.post("/ingest")
def ingest(req: IngestRequest, background: BackgroundTasks):
    background.add_task(load_and_chunk_document, req.path, req.source, req.metadata)
    return {"status": "ingestion_started"}


@router.post("/search", response_model=SearchResponse)
def search(req: SearchRequest):
    results = retriever.search(req.query, top_k=req.top_k)
    return SearchResponse(query=req.query, results=results)
