# DocuSense

DocuSense is a production-style semantic search and optional RAG (Retrieval-Augmented Generation) scaffold built around the Endee vector database. It demonstrates document ingestion, embedding generation, fast vector indexing/querying, and an optional LLM-backed RAG layer.

**Goals**
- Ingest large technical documents (PDF, MD, TXT)
- Chunk and embed content with sentence-transformers
- Index and search vectors in Endee for low-latency semantic retrieval
- Optional RAG prompt builder to produce grounded answers

**Architecture (high-level)**

Raw documents -> Ingestion (parsing + chunking) -> Embeddings -> Endee (index) -> Retrieval -> API/RAG

```
Raw Docs (PDF/MD/TXT)
	↓
Ingestion (loader, chunker)
	↓
Embeddings (SentenceTransformers)
	↓
Endee Vector DB (index, ANN search)
	↓
Retrieval + optional RAG
	↓
FastAPI API (/ingest, /search)
```

What this repo provides
- FastAPI service and endpoints: [app/main.py](app/main.py), [app/api.py](app/api.py)
- Document ingestion and chunking: [ingestion/loader.py](ingestion/loader.py), [ingestion/chunker.py](ingestion/chunker.py)
- Embedding pipeline: [embeddings/embedder.py](embeddings/embedder.py)
- Endee integration (HTTP SDK wrapper + in-memory fallback): [vector_store/endee_client.py](vector_store/endee_client.py)
- Retrieval + RAG helper: [retrieval/search.py](retrieval/search.py), [retrieval/rag.py](retrieval/rag.py)

Requirements
- Python 3.10+
- Docker (optional, for containerized run)
- Endee server (local or remote) if you want persistent vector storage

Quickstart — Docker (recommended for first run)

1. Build and start the app (local Endee optional):

```bash
docker compose build
docker compose up
```

2. By default the app runs on port 8000. Health check:

```bash
curl http://localhost:8000/health
```

Enabling Endee
- By default the project uses an in-memory fallback store for development.
- To use a real Endee server set these environment variables in your shell or in `docker-compose.yml`:

	- `USE_ENDEE=true`
	- `ENDEE_HOST=http://<endee-host>:<port>`
	- `NDD_AUTH_TOKEN` or `ENDEE_API_KEY` (optional, used as Bearer token)

Example (local run):

```bash
export USE_ENDEE=true
export ENDEE_HOST=http://your-endee:8080
export NDD_AUTH_TOKEN=your_token_here
docker compose up --build
```

Endee SDK (python) quickstart
- The repository includes a small SDK-like wrapper at [vector_store/endee_client.py](vector_store/endee_client.py).
- Usage example (Python):

```python
from vector_store.endee_client import client, Endee, Precision

# optional: override base url
client.set_base_url('http://0.0.0.0:8081/api/v1')

# create index
client.create_index(name='documents', dimension=384, space_type='cosine', precision=Precision.INT8D)

# get index and upsert
idx = client.get_index('documents')
idx.upsert([{ 'id':'doc1','vector':[0.1,0.2,...],'meta':{'title':'First'}}])

# query
res = idx.query(vector=[0.12,0.23,...], top_k=5)
```

API endpoints (FastAPI)
- `GET /health` — basic health check
- `POST /ingest` — start ingestion of a document (background task)
	- Payload: `{ "path": "/app/data/raw_docs/sample.pdf", "source": "local", "metadata": {...} }`
- `POST /search` — semantic search
	- Payload: `{ "query": "How does the architecture work?", "top_k": 5 }`

Curl examples

```bash
# Ingest a file (file must be accessible to the container or local path)
curl -X POST http://localhost:8000/ingest -H "Content-Type: application/json" \
	-d '{"path":"/app/data/raw_docs/sample.pdf","source":"local","metadata":{"domain":"ai"}}'

# Search
curl -X POST http://localhost:8000/search -H "Content-Type: application/json" \
	-d '{"query":"Explain the architecture","top_k":5}'
```

Notes about Endee integration
- The SDK wrapper expects Endee endpoints in Quickstart form (`/indexes`, `/indexes/{name}/vectors/upsert`, `/indexes/{name}/vectors/query`, etc.). If your Endee deployment uses a different API shape or an official SDK, update `vector_store/endee_client.py` accordingly.
- Upsert payload supports dense `vector` and hybrid `sparse_indices`/`sparse_values` fields.
- If `USE_ENDEE` is false (default), the code uses an in-memory vector store that supports simple cosine-like dot-product similarity (vectors should be normalized for cosine search).

Development tips
- The first run will download the sentence-transformers model used by `embeddings/embedder.py` — this can take time and network bandwidth.
- Mount a `data/` folder into the container (see `docker-compose.yml` volume) to make documents available to the ingest endpoint.

Next steps
- Swap the in-memory fallback with a production Endee deployment (set `USE_ENDEE=true`).
- Add authentication headers or integrate the official Endee Python SDK if available.
- Add a sample ingestion script at `scripts/ingest_sample.py` to demonstrate end-to-end indexing and query.

Files of interest
- [app/main.py](app/main.py) — FastAPI entry
- [app/api.py](app/api.py) — API routes
- [ingestion/loader.py](ingestion/loader.py) — document loader + chunker + upsert wiring
- [embeddings/embedder.py](embeddings/embedder.py) — embedder wrapper
- [vector_store/endee_client.py](vector_store/endee_client.py) — Endee SDK wrapper + fallback

If you want, I can add a small `scripts/ingest_sample.py` and a `.env.example` showing the env vars to run Endee in production mode.

## Examples

1) Ingest + Search via curl

```bash
# Ingest a file (file must be accessible to the container or local path)
curl -X POST http://localhost:8000/ingest -H "Content-Type: application/json" \
	-d '{"path":"/app/data/raw_docs/sample.pdf","source":"local","metadata":{"domain":"ai"}}'

# After ingestion (background), run a search
curl -X POST http://localhost:8000/search -H "Content-Type: application/json" \
	-d '{"query":"What is the system architecture?","top_k":5}'
```

Example search response (simplified):

```json
{
	"query": "What is the system architecture?",
	"results": [
		{"doc_id": "sample","chunk_id": 0,"text": "...architecture summary...","score": 0.92},
		{"doc_id": "sample","chunk_id": 1,"text": "...detailed design...","score": 0.88}
	]
}
```

2) Python end-to-end (index, upsert, query)

```python
from embeddings.embedder import Embedder
from vector_store.endee_client import client

# Create index (once)
client.create_index(name='documents', dimension=384)
idx = client.get_index('documents')

# Prepare text and embed
texts = ['Intro to system architecture...']
embedder = Embedder()
vectors = embedder.encode(texts)

# Upsert into Endee (or in-memory fallback)
records = [{'doc_id':'sample','chunk_id':0,'text':texts[0],'metadata':{'source':'local'}}]
client.upsert(vectors, records, index_name='documents')

# Query
qvec = embedder.encode_query('Describe the architecture')
res = client.query(vector=qvec.tolist(), top_k=3, index_name='documents')
print(res)
```

3) RAG prompt example

```python
from retrieval.rag import build_rag_prompt

# Assume `res` from retrieval is a list of chunks
context = res  # list of dicts with `text`
prompt = build_rag_prompt(context, 'Explain the architecture in simple terms')
print(prompt)
```

## Use Cases

- Internal engineering knowledge base: index design docs, runbooks, API specs to surface relevant passages for engineers.
- Developer copilot / IDE assistant: retrieve relevant code examples, docs, and suggest fixes or code snippets.
- Research paper search: ingest PDFs and support semantic queries across papers (citations, methods, results).
- Customer support & KB: retrieve relevant KB articles, past tickets, and craft answers with RAG to reduce resolution time.
- Compliance & legal research: surface clauses or references across large corpora of contracts and regulations.
- SRE / runbooks: quick retrieval of incident postmortems, remediation steps, and alert runbooks during on-call.

Each use case benefits from Endee's low-latency ANN search and ability to store metadata and filters to scope queries.