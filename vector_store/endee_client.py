import os
from enum import Enum
from typing import List, Dict, Any, Optional

import numpy as np
import requests


# Simple Endee Python SDK wrapper (HTTP) with in-memory fallback for development.
# Implements: Endee.create_index, get_index, Index.upsert, Index.query, delete_index.

DEFAULT_HOST = os.getenv("ENDEE_HOST", "http://localhost:8080")
DEFAULT_API_KEY = os.getenv("NDD_AUTH_TOKEN") or os.getenv("ENDEE_API_KEY")
USE_ENDEE = os.getenv("USE_ENDEE", "false").lower() in ("1", "true", "yes")


class Precision(str, Enum):
    INT8D = "INT8D"
    FP32 = "FP32"


class InMemoryStore:
    def __init__(self):
        self.vectors: List[np.ndarray] = []
        self.records: List[Dict[str, Any]] = []

    def upsert(self, vectors: List[np.ndarray], records: List[Dict]):
        for v, r in zip(vectors, records):
            self.vectors.append(np.asarray(v))
            self.records.append(r)

    def query(self, q_vector: np.ndarray, top_k: int = 5):
        if not self.vectors:
            return []
        mat = np.vstack(self.vectors)
        scores = mat.dot(q_vector)
        idx = np.argsort(-scores)[:top_k]
        out = []
        for i in idx:
            rec = self.records[i]
            out.append({
                "id": rec.get("chunk_id") or rec.get("doc_id"),
                "similarity": float(scores[i]),
                "meta": rec.get("metadata"),
                "text": rec.get("text"),
            })
        return out


_fallback_store = InMemoryStore()


class Index:
    def __init__(self, client: "Endee", name: str):
        self.client = client
        self.name = name

    def upsert(self, vectors: List[Dict[str, Any]]):
        payload = {"vectors": []}
        for v in vectors:
            item: Dict[str, Any] = {"id": v["id"]}
            if "vector" in v:
                item["vector"] = [float(x) for x in v["vector"]]
            if "meta" in v:
                item["meta"] = v["meta"]
            if "filter" in v:
                item["filter"] = v["filter"]
            if "sparse_indices" in v:
                item["sparse_indices"] = v["sparse_indices"]
            if "sparse_values" in v:
                item["sparse_values"] = v["sparse_values"]
            payload["vectors"].append(item)

        if self.client.enabled:
            url = f"{self.client.base_url}/indexes/{self.name}/vectors/upsert"
            resp = requests.post(url, json=payload, headers=self.client._headers(), timeout=self.client.timeout)
            resp.raise_for_status()
            return resp.json()
        else:
            records = []
            vecs = []
            for item in payload["vectors"]:
                records.append({
                    "doc_id": self.name,
                    "chunk_id": item.get("id"),
                    "text": (item.get("meta") or {}).get("text"),
                    "metadata": item.get("meta", {}),
                })
                vecs.append(np.asarray(item.get("vector")))
            _fallback_store.upsert(vecs, records)
            return {"upserted": len(vecs)}

    def query(self,
              vector: Optional[List[float]] = None,
              top_k: int = 10,
              ef: Optional[int] = None,
              include_vectors: bool = False,
              filters: Optional[List[Dict[str, Any]]] = None,
              sparse_indices: Optional[List[int]] = None,
              sparse_values: Optional[List[float]] = None,
              ) -> List[Dict[str, Any]]:
        if self.client.enabled:
            body: Dict[str, Any] = {"query": {"values": vector or [], "top_k": top_k}}
            if ef is not None:
                body["query"]["ef"] = ef
            if include_vectors:
                body["query"]["include_vectors"] = True
            if filters is not None:
                body["query"]["filter"] = filters
            if sparse_indices is not None and sparse_values is not None:
                body["query"]["sparse_indices"] = sparse_indices
                body["query"]["sparse_values"] = sparse_values

            url = f"{self.client.base_url}/indexes/{self.name}/vectors/query"
            resp = requests.post(url, json=body, headers=self.client._headers(), timeout=self.client.timeout)
            resp.raise_for_status()
            data = resp.json()
            results = []
            items = data.get("results") if isinstance(data, dict) and "results" in data else data
            for it in items or []:
                results.append({
                    "id": it.get("id") or it.get("vector_id"),
                    "similarity": float(it.get("score") or it.get("similarity", 0.0)),
                    "meta": it.get("metadata") or it.get("meta"),
                    "text": (it.get("metadata") or {}).get("text") if isinstance(it.get("metadata"), dict) else None,
                })
            return results
        else:
            if vector is None:
                return []
            qv = np.asarray(vector)
            return _fallback_store.query(qv, top_k=top_k)

    def delete_vector(self, vid: str):
        if self.client.enabled:
            url = f"{self.client.base_url}/indexes/{self.name}/vectors/delete"
            payload = {"id": vid}
            resp = requests.post(url, json=payload, headers=self.client._headers(), timeout=self.client.timeout)
            resp.raise_for_status()
            return resp.json()
        else:
            for i, r in enumerate(_fallback_store.records):
                if r.get("chunk_id") == vid or r.get("doc_id") == vid:
                    _fallback_store.records.pop(i)
                    _fallback_store.vectors.pop(i)
                    return {"deleted": vid}
            return {"deleted": 0}

    def get_vector(self, vid: str):
        if self.client.enabled:
            url = f"{self.client.base_url}/indexes/{self.name}/vectors/{vid}"
            resp = requests.get(url, headers=self.client._headers(), timeout=self.client.timeout)
            resp.raise_for_status()
            return resp.json()
        else:
            for i, r in enumerate(_fallback_store.records):
                if r.get("chunk_id") == vid or r.get("doc_id") == vid:
                    return {"id": vid, "vector": _fallback_store.vectors[i].tolist(), "meta": r.get("metadata")}
            return None


class Endee:
    def __init__(self, api_key: Optional[str] = None, base_url: Optional[str] = None, timeout: int = 10):
        self.api_key = api_key or DEFAULT_API_KEY
        self.base_url = (base_url or DEFAULT_HOST).rstrip("/")
        self.timeout = timeout
        self.enabled = USE_ENDEE or bool(self.api_key) or (base_url is not None and base_url != DEFAULT_HOST)

    def _headers(self) -> Dict[str, str]:
        h = {"Content-Type": "application/json"}
        if self.api_key:
            h["Authorization"] = f"Bearer {self.api_key}"
        return h

    def set_base_url(self, url: str):
        self.base_url = url.rstrip("/")

    def create_index(self, name: str, dimension: int, sparse_dim: Optional[int] = None, space_type: str = "cosine", precision: Optional[Precision] = None, M: Optional[int] = None, ef_con: Optional[int] = None):
        payload: Dict[str, Any] = {"name": name, "dimension": dimension, "space_type": space_type}
        if sparse_dim is not None:
            payload["sparse_dim"] = sparse_dim
        if precision is not None:
            payload["precision"] = precision.value
        if M is not None:
            payload["M"] = M
        if ef_con is not None:
            payload["ef_construction"] = ef_con

        if not self.enabled:
            return {"created": name}
        url = f"{self.base_url}/indexes"
        resp = requests.post(url, json=payload, headers=self._headers(), timeout=self.timeout)
        resp.raise_for_status()
        return resp.json()

    def delete_index(self, name: str):
        if not self.enabled:
            return {"deleted": name}
        url = f"{self.base_url}/indexes/{name}"
        resp = requests.delete(url, headers=self._headers(), timeout=self.timeout)
        resp.raise_for_status()
        return resp.json()

    def list_indexes(self) -> List[Dict[str, Any]]:
        if not self.enabled:
            return []
        url = f"{self.base_url}/indexes"
        resp = requests.get(url, headers=self._headers(), timeout=self.timeout)
        resp.raise_for_status()
        return resp.json()

    def get_index(self, name: str) -> Index:
        return Index(self, name)

    def upsert(self, vectors: List[np.ndarray], records: List[Dict[str, Any]], index_name: str = "docusense"):
        idx = self.get_index(index_name)
        payload_vectors = []
        for v, r in zip(vectors, records):
            payload_vectors.append({
                "id": f"{r.get('doc_id')}_{r.get('chunk_id')}",
                "vector": np.asarray(v).astype(float).tolist(),
                "meta": {**(r.get("metadata") or {}), "text": r.get("text")},
            })
        return idx.upsert(payload_vectors)

    def query(self, vector: List[float], top_k: int = 5, index_name: str = "docusense"):
        idx = self.get_index(index_name)
        return idx.query(vector=vector, top_k=top_k)


# default client instance
client = Endee(api_key=DEFAULT_API_KEY, base_url=DEFAULT_HOST)
import os
from enum import Enum
from typing import List, Dict, Any, Optional

import numpy as np
import requests


# Simple Endee Python SDK wrapper (HTTP) with in-memory fallback for development.
# Matches the Quickstart: Endee.create_index, get_index, Index.upsert, Index.query, delete_index.

DEFAULT_HOST = os.getenv("ENDEE_HOST", "http://localhost:8080")
DEFAULT_API_KEY = os.getenv("NDD_AUTH_TOKEN") or os.getenv("ENDEE_API_KEY")
USE_ENDEE = os.getenv("USE_ENDEE", "false").lower() in ("1", "true", "yes")


class Precision(str, Enum):
    INT8D = "INT8D"
    FP32 = "FP32"


class InMemoryStore:
    def __init__(self):
        self.vectors: List[np.ndarray] = []
        self.records: List[Dict[str, Any]] = []

    def upsert(self, vectors: List[np.ndarray], records: List[Dict]):
        for v, r in zip(vectors, records):
            self.vectors.append(np.asarray(v))
            self.records.append(r)

    def query(self, q_vector: np.ndarray, top_k: int = 5):
        if not self.vectors:
            return []
        mat = np.vstack(self.vectors)
        scores = mat.dot(q_vector)
        idx = np.argsort(-scores)[:top_k]
        out = []
        for i in idx:
            rec = self.records[i]
            out.append({
                "id": rec.get("chunk_id") or rec.get("doc_id"),
                "similarity": float(scores[i]),
                "meta": rec.get("metadata"),
                "text": rec.get("text"),
            })
        return out


_fallback_store = InMemoryStore()


class Index:
    def __init__(self, client: "Endee", name: str):
        self.client = client
        self.name = name

    def upsert(self, vectors: List[Dict[str, Any]]):
        payload = {"vectors": []}
        for v in vectors:
            item: Dict[str, Any] = {"id": v["id"]}
            if "vector" in v:
                item["vector"] = [float(x) for x in v["vector"]]
            if "meta" in v:
                item["meta"] = v["meta"]
            if "filter" in v:
                item["filter"] = v["filter"]
            if "sparse_indices" in v:
                item["sparse_indices"] = v["sparse_indices"]
            if "sparse_values" in v:
                item["sparse_values"] = v["sparse_values"]
            payload["vectors"].append(item)

        if self.client.enabled:
            url = f"{self.client.base_url}/indexes/{self.name}/vectors/upsert"
            resp = requests.post(url, json=payload, headers=self.client._headers(), timeout=self.client.timeout)
            resp.raise_for_status()
            return resp.json()
        else:
            records = []
            vecs = []
            for item in payload["vectors"]:
                records.append({
                    "doc_id": self.name,
                    "chunk_id": item.get("id"),
                    "text": (item.get("meta") or {}).get("text"),
                    "metadata": item.get("meta", {}),
                })
                vecs.append(np.asarray(item.get("vector")))
            _fallback_store.upsert(vecs, records)
            return {"upserted": len(vecs)}

    def query(self,
              vector: Optional[List[float]] = None,
              top_k: int = 10,
              ef: Optional[int] = None,
              include_vectors: bool = False,
              filters: Optional[List[Dict[str, Any]]] = None,
              sparse_indices: Optional[List[int]] = None,
              sparse_values: Optional[List[float]] = None,
              ) -> List[Dict[str, Any]]:
        if self.client.enabled:
            body: Dict[str, Any] = {"query": {"values": vector or [], "top_k": top_k}}
            if ef is not None:
                body["query"]["ef"] = ef
            if include_vectors:
                body["query"]["include_vectors"] = True
            if filters is not None:
                body["query"]["filter"] = filters
            if sparse_indices is not None and sparse_values is not None:
                body["query"]["sparse_indices"] = sparse_indices
                body["query"]["sparse_values"] = sparse_values

            url = f"{self.client.base_url}/indexes/{self.name}/vectors/query"
            resp = requests.post(url, json=body, headers=self.client._headers(), timeout=self.client.timeout)
            resp.raise_for_status()
            data = resp.json()
            results = []
            items = data.get("results") if isinstance(data, dict) and "results" in data else data
            for it in items or []:
                results.append({
                    "id": it.get("id") or it.get("vector_id"),
                    "similarity": float(it.get("score") or it.get("similarity", 0.0)),
                    "meta": it.get("metadata") or it.get("meta"),
                    "text": (it.get("metadata") or {}).get("text") if isinstance(it.get("metadata"), dict) else None,
                })
            return results
        else:
            if vector is None:
                return []
            qv = np.asarray(vector)
            return _fallback_store.query(qv, top_k=top_k)

    def delete_vector(self, vid: str):
        if self.client.enabled:
            url = f"{self.client.base_url}/indexes/{self.name}/vectors/delete"
            payload = {"id": vid}
            resp = requests.post(url, json=payload, headers=self.client._headers(), timeout=self.client.timeout)
            resp.raise_for_status()
            return resp.json()
        else:
            for i, r in enumerate(_fallback_store.records):
                if r.get("chunk_id") == vid or r.get("doc_id") == vid:
                    _fallback_store.records.pop(i)
                    _fallback_store.vectors.pop(i)
                    return {"deleted": vid}
            return {"deleted": 0}

    def get_vector(self, vid: str):
        if self.client.enabled:
            url = f"{self.client.base_url}/indexes/{self.name}/vectors/{vid}"
            resp = requests.get(url, headers=self.client._headers(), timeout=self.client.timeout)
            resp.raise_for_status()
            return resp.json()
        else:
            for i, r in enumerate(_fallback_store.records):
                if r.get("chunk_id") == vid or r.get("doc_id") == vid:
                    return {"id": vid, "vector": _fallback_store.vectors[i].tolist(), "meta": r.get("metadata")}
            return None


class Endee:
    def __init__(self, api_key: Optional[str] = None, base_url: Optional[str] = None, timeout: int = 10):
        self.api_key = api_key or DEFAULT_API_KEY
        self.base_url = (base_url or DEFAULT_HOST).rstrip("/")
        self.timeout = timeout
        self.enabled = USE_ENDEE or bool(self.api_key) or (base_url is not None and base_url != DEFAULT_HOST)

    def _headers(self) -> Dict[str, str]:
        h = {"Content-Type": "application/json"}
        if self.api_key:
            h["Authorization"] = f"Bearer {self.api_key}"
        return h

    def set_base_url(self, url: str):
        self.base_url = url.rstrip("/")

    def create_index(self, name: str, dimension: int, sparse_dim: Optional[int] = None, space_type: str = "cosine", precision: Optional[Precision] = None, M: Optional[int] = None, ef_con: Optional[int] = None):
        payload: Dict[str, Any] = {"name": name, "dimension": dimension, "space_type": space_type}
        if sparse_dim is not None:
            payload["sparse_dim"] = sparse_dim
        if precision is not None:
            payload["precision"] = precision.value
        if M is not None:
            payload["M"] = M
        if ef_con is not None:
            payload["ef_construction"] = ef_con

        if not self.enabled:
            return {"created": name}
        url = f"{self.base_url}/indexes"
        resp = requests.post(url, json=payload, headers=self._headers(), timeout=self.timeout)
        resp.raise_for_status()
        return resp.json()

    def delete_index(self, name: str):
        if not self.enabled:
            return {"deleted": name}
        url = f"{self.base_url}/indexes/{name}"
        resp = requests.delete(url, headers=self._headers(), timeout=self.timeout)
        resp.raise_for_status()
        return resp.json()

    def list_indexes(self) -> List[Dict[str, Any]]:
        if not self.enabled:
            return []
        url = f"{self.base_url}/indexes"
        resp = requests.get(url, headers=self._headers(), timeout=self.timeout)
        resp.raise_for_status()
        return resp.json()

    def get_index(self, name: str) -> Index:
        return Index(self, name)

    def upsert(self, vectors: List[np.ndarray], records: List[Dict[str, Any]], index_name: str = "docusense"):
        idx = self.get_index(index_name)
        payload_vectors = []
        for v, r in zip(vectors, records):
            payload_vectors.append({
                "id": f"{r.get('doc_id')}_{r.get('chunk_id')}",
                "vector": np.asarray(v).astype(float).tolist(),
                "meta": {**(r.get("metadata") or {}), "text": r.get("text")},
            })
        return idx.upsert(payload_vectors)

    def query(self, vector: List[float], top_k: int = 5, index_name: str = "docusense"):
        idx = self.get_index(index_name)
        return idx.query(vector=vector, top_k=top_k)


# default client instance
client = Endee(api_key=DEFAULT_API_KEY, base_url=DEFAULT_HOST)
import os
import numpy as np
import requests
from enum import Enum
from typing import List, Dict, Any, Optional


DEFAULT_HOST = os.getenv("ENDEE_HOST", "http://localhost:8080")
DEFAULT_API_KEY = os.getenv("NDD_AUTH_TOKEN") or os.getenv("ENDEE_API_KEY")
USE_ENDEE = os.getenv("USE_ENDEE", "false").lower() in ("1", "true", "yes")


class Precision(str, Enum):
    INT8D = "INT8D"
    FP32 = "FP32"


class InMemoryStore:
    def __init__(self):
        self.vectors: List[np.ndarray] = []
        self.records: List[Dict[str, Any]] = []

    def upsert(self, vectors: List[np.ndarray], records: List[Dict]):
        for v, r in zip(vectors, records):
            self.vectors.append(np.asarray(v))
            self.records.append(r)

    def query(self, q_vector: np.ndarray, top_k: int = 5):
        if not self.vectors:
            return []
        mat = np.vstack(self.vectors)
        scores = mat.dot(q_vector)
        idx = np.argsort(-scores)[:top_k]
        out = []
        for i in idx:
            rec = self.records[i].copy()
            out.append({"id": rec.get("chunk_id") or rec.get("doc_id"), "similarity": float(scores[i]), "meta": rec.get("metadata"), "text": rec.get("text")})
        return out


_fallback_store = InMemoryStore()


class Index:
    def __init__(self, client: "Endee", name: str):
        self.client = client
        self.name = name

    def upsert(self, vectors: List[Dict]):
        payload = {"index": self.name, "vectors": []}
        for v in vectors:
            item: Dict[str, Any] = {"id": v["id"]}
            if "vector" in v:
                item["vector"] = list(map(float, v["vector"]))
            if "meta" in v:
                item["meta"] = v["meta"]
            if "filter" in v:
                item["filter"] = v["filter"]
            if "sparse_indices" in v:
                item["sparse_indices"] = v["sparse_indices"]
            if "sparse_values" in v:
                item["sparse_values"] = v["sparse_values"]
            payload["vectors"].append(item)

        if self.client.enabled:
            url = f"{self.client.base_url}/indexes/{self.name}/vectors/upsert"
            resp = requests.post(url, json=payload, headers=self.client._headers(), timeout=self.client.timeout)
            resp.raise_for_status()
            return resp.json()
        else:
            records = []
            vecs = []
            for item in payload["vectors"]:
                records.append({
                    "doc_id": self.name,
                    "chunk_id": item.get("id"),
                    "text": (item.get("meta") or {}).get("text"),
                    "metadata": item.get("meta", {}),
                })
                vecs.append(np.asarray(item.get("vector")))
            _fallback_store.upsert(vecs, records)
            return {"upserted": len(vecs)}

    def query(self,
              vector: Optional[List[float]] = None,
              top_k: int = 10,
              ef: Optional[int] = None,
              include_vectors: bool = False,
              filters: Optional[List[Dict]] = None,
              sparse_indices: Optional[List[int]] = None,
              sparse_values: Optional[List[float]] = None,
              ):
        if self.client.enabled:
            payload: Dict[str, Any] = {"query": {"values": vector or [], "top_k": top_k}}
            if ef is not None:
                payload["query"]["ef"] = ef
            if include_vectors:
                payload["query"]["include_vectors"] = True
            if filters is not None:
                payload["query"]["filter"] = filters
            if sparse_indices is not None and sparse_values is not None:
                payload["query"]["sparse_indices"] = sparse_indices
                payload["query"]["sparse_values"] = sparse_values
            url = f"{self.client.base_url}/indexes/{self.name}/vectors/query"
            resp = requests.post(url, json=payload, headers=self.client._headers(), timeout=self.client.timeout)
            resp.raise_for_status()
            data = resp.json()
            # Normalize to list of {id, similarity, meta, text}
            results = []
            for it in data.get("results", []) if isinstance(data, dict) else data:
                results.append({
                    "id": it.get("id") or it.get("vector_id"),
                    "similarity": float(it.get("score") or it.get("similarity", 0.0)),
                    "meta": it.get("metadata") or it.get("meta"),
                    "text": (it.get("metadata") or {}).get("text") if isinstance(it.get("metadata"), dict) else None,
                })
            return results
        else:
            if vector is None:
                return []
            qv = np.asarray(vector)
            out = _fallback_store.query(qv, top_k=top_k)
            return out

    def delete_vector(self, vid: str):
        if self.client.enabled:
            url = f"{self.client.base_url}/indexes/{self.name}/vectors/delete"
            payload = {"id": vid}
            resp = requests.post(url, json=payload, headers=self.client._headers(), timeout=self.client.timeout)
            resp.raise_for_status()
            return resp.json()
        else:
            for i, r in enumerate(_fallback_store.records):
                if r.get("chunk_id") == vid or r.get("doc_id") == vid:
                    _fallback_store.records.pop(i)
                    _fallback_store.vectors.pop(i)
                    return {"deleted": vid}
            return {"deleted": 0}

    def get_vector(self, vid: str):
        if self.client.enabled:
            url = f"{self.client.base_url}/indexes/{self.name}/vectors/{vid}"
            resp = requests.get(url, headers=self.client._headers(), timeout=self.client.timeout)
            resp.raise_for_status()
            return resp.json()
        else:
            for i, r in enumerate(_fallback_store.records):
                if r.get("chunk_id") == vid or r.get("doc_id") == vid:
                    return {"id": vid, "vector": _fallback_store.vectors[i].tolist(), "meta": r.get("metadata")}
            return None


class Endee:
    def __init__(self, api_key: Optional[str] = None, base_url: Optional[str] = None, timeout: int = 10):
        self.api_key = api_key or DEFAULT_API_KEY
        self.base_url = (base_url or DEFAULT_HOST).rstrip("/")
        self.timeout = timeout
        # enabled when explicitly requested or when base_url is not default
        self.enabled = USE_ENDEE or (base_url is not None and base_url != DEFAULT_HOST)

    def _headers(self):
        h = {"Content-Type": "application/json"}
        if self.api_key:
            h["Authorization"] = f"Bearer {self.api_key}"
        return h

    def set_base_url(self, url: str):
        self.base_url = url.rstrip("/")

    def create_index(self, name: str, dimension: int, sparse_dim: Optional[int] = None, space_type: str = "cosine", precision: Optional[Precision] = None, M: Optional[int] = None, ef_con: Optional[int] = None):
        payload: Dict[str, Any] = {"name": name, "dimension": dimension, "space_type": space_type}
        if sparse_dim is not None:
            payload["sparse_dim"] = sparse_dim
        if precision is not None:
            payload["precision"] = precision.value if isinstance(precision, Precision) else str(precision)
        if M is not None:
            payload["M"] = M
        if ef_con is not None:
            payload["ef_construction"] = ef_con

        if not self.enabled:
            return {"created": name}
        url = f"{self.base_url}/indexes"
        resp = requests.post(url, json=payload, headers=self._headers(), timeout=self.timeout)
        resp.raise_for_status()
        return resp.json()

    def delete_index(self, name: str):
        if not self.enabled:
            return {"deleted": name}
        url = f"{self.base_url}/indexes/{name}"
        resp = requests.delete(url, headers=self._headers(), timeout=self.timeout)
        resp.raise_for_status()
        return resp.json()

    def list_indexes(self):
        if not self.enabled:
            return []
        url = f"{self.base_url}/indexes"
        resp = requests.get(url, headers=self._headers(), timeout=self.timeout)
        resp.raise_for_status()
        return resp.json()

    def get_index(self, name: str) -> Index:
        return Index(self, name)


# convenience methods preserved
    def upsert(self, vectors: List[np.ndarray], records: List[Dict], index_name: str = "docusense"):
        idx = self.get_index(index_name)
        payload_vectors = []
        for v, r in zip(vectors, records):
            payload_vectors.append({
                "id": f"{r.get('doc_id')}_{r.get('chunk_id')}",
                "vector": np.asarray(v).astype(float).tolist(),
                "meta": {**(r.get("metadata") or {}), "text": r.get("text")},
            })
        return idx.upsert(payload_vectors)

    def query(self, vector: List[float], top_k: int = 5, index_name: str = "docusense"):
        idx = self.get_index(index_name)
        return idx.query(vector=vector, top_k=top_k)


# default client instance for compatibility
client = Endee(api_key=DEFAULT_API_KEY, base_url=DEFAULT_HOST)
import os
import numpy as np
import requests
from typing import List, Dict, Any

USE_ENDEE = os.getenv("USE_ENDEE", "false").lower() in ("1", "true", "yes")
ENDEE_HOST = os.getenv("ENDEE_HOST", "http://localhost:8080").rstrip("/")


class InMemoryStore:
    def __init__(self):
        self.vectors: List[np.ndarray] = []
        self.records: List[Dict[str, Any]] = []

    def upsert(self, vectors: List[np.ndarray], records: List[Dict]):
        for v, r in zip(vectors, records):
            self.vectors.append(np.asarray(v))
            self.records.append(r)

    def query(self, q_vector: np.ndarray, top_k: int = 5):
        if not self.vectors:
            return []
        mat = np.vstack(self.vectors)
        scores = mat.dot(q_vector)
        idx = np.argsort(-scores)[:top_k]
        return [{**self.records[i], "score": float(scores[i])} for i in idx]


# Single global fallback store for dev
_fallback_store = InMemoryStore()


class EndeeClient:
    def __init__(self, timeout: int = 10):
        self.enabled = USE_ENDEE
        self.host = ENDEE_HOST
        self.timeout = timeout

    def _serialize_vector(self, v: np.ndarray) -> List[float]:
        return np.asarray(v).astype(float).tolist()

    def upsert(self, vectors: List[np.ndarray], records: List[Dict]):
        if self.enabled:
            payload = {"vectors": []}
            for v, r in zip(vectors, records):
                vec_list = self._serialize_vector(v)
                item = {
                    "id": f"{r.get('doc_id')}_{r.get('chunk_id')}",
                    "values": vec_list,
                    "metadata": {**(r.get("metadata") or {}), "text": r.get("text")},
                }
                payload["vectors"].append(item)
            url = f"{self.host}/vectors/upsert"
            resp = requests.post(url, json=payload, timeout=self.timeout)
            resp.raise_for_status()
            return resp.json()
        else:
            _fallback_store.upsert(vectors, records)
import os
import numpy as np
import requests
from typing import List, Dict, Any, Optional

DEFAULT_HOST = os.getenv("ENDEE_HOST", "http://localhost:8080")
DEFAULT_API_KEY = os.getenv("ENDEE_API_KEY")


class InMemoryStore:
    def __init__(self):
        self.vectors: List[np.ndarray] = []
        self.records: List[Dict[str, Any]] = []

    def upsert(self, vectors: List[np.ndarray], records: List[Dict]):
        for v, r in zip(vectors, records):
            self.vectors.append(np.asarray(v))
            self.records.append(r)

    def query(self, q_vector: np.ndarray, top_k: int = 5):
        if not self.vectors:
            return []
        mat = np.vstack(self.vectors)
        scores = mat.dot(q_vector)
        idx = np.argsort(-scores)[:top_k]
        return [{**self.records[i], "score": float(scores[i])} for i in idx]


_fallback_store = InMemoryStore()


class Index:
    def __init__(self, client: "Endee", name: str):
        self.client = client
        self.name = name

    def upsert(self, vectors: List[Dict]):
        payload = {"index": self.name, "vectors": []}
        for v in vectors:
            item = {}
            # Support both 'vector' and 'values' keys
            if "vector" in v:
                item["vector"] = list(map(float, v["vector"]))
            elif "values" in v:
                item["vector"] = list(map(float, v["values"]))
            item["id"] = v["id"]
            if "meta" in v:
                item["meta"] = v["meta"]
            if "filter" in v:
                item["filter"] = v["filter"]
            if "sparse_indices" in v:
                item["sparse_indices"] = v["sparse_indices"]
            if "sparse_values" in v:
                item["sparse_values"] = v["sparse_values"]
            payload["vectors"].append(item)

        if self.client.enabled:
            url = f"{self.client.base_url}/vectors/upsert"
            resp = requests.post(url, json=payload, headers=self.client._headers(), timeout=self.client.timeout)
            resp.raise_for_status()
            return resp.json()
        else:
            # For in-memory, expect vectors as raw numpy arrays or lists in 'vector'
            records = []
            vecs = []
            for item in payload["vectors"]:
                records.append({
                    "doc_id": self.name,
                    "chunk_id": item.get("id"),
                    "text": (item.get("meta") or {}).get("text"),
                    "metadata": item.get("meta", {}),
                })
                vecs.append(np.asarray(item.get("vector")))
            _fallback_store.upsert(vecs, records)
            return {"upserted": len(vecs)}

    def query(self,
              vector: Optional[List[float]] = None,
              top_k: int = 10,
              ef: Optional[int] = None,
              include_vectors: bool = False,
              filter: Optional[List[Dict]] = None,
              sparse_indices: Optional[List[int]] = None,
              sparse_values: Optional[List[float]] = None,
              ):
        if self.client.enabled:
            payload: Dict[str, Any] = {"index": self.name}
            # Build query body following Endee expected shape
            q = {"values": vector or [], "top_k": top_k}
            if ef is not None:
                q["ef"] = ef
            if include_vectors:
                q["include_vectors"] = True
            if filter is not None:
                q["filter"] = filter
            if sparse_indices is not None and sparse_values is not None:
                q["sparse_indices"] = sparse_indices
                q["sparse_values"] = sparse_values
            payload["query"] = q
            url = f"{self.client.base_url}/vectors/query"
            resp = requests.post(url, json=payload, headers=self.client._headers(), timeout=self.client.timeout)
            resp.raise_for_status()
            return resp.json()
        else:
            if vector is None:
                return []
            qv = np.asarray(vector)
            out = _fallback_store.query(qv, top_k=top_k)
            return out

    def delete_vector(self, vid: str):
        if self.client.enabled:
            url = f"{self.client.base_url}/vectors/delete"
            payload = {"index": self.name, "id": vid}
            resp = requests.post(url, json=payload, headers=self.client._headers(), timeout=self.client.timeout)
            resp.raise_for_status()
            return resp.json()
        else:
            # naive in-memory delete
            for i, r in enumerate(_fallback_store.records):
                if r.get("chunk_id") == vid or r.get("doc_id") == vid:
                    _fallback_store.records.pop(i)
                    _fallback_store.vectors.pop(i)
                    return {"deleted": vid}
            return {"deleted": 0}

    def get_vector(self, vid: str):
        if self.client.enabled:
            url = f"{self.client.base_url}/vectors/{vid}?index={self.name}"
            resp = requests.get(url, headers=self.client._headers(), timeout=self.client.timeout)
            resp.raise_for_status()
            return resp.json()
        else:
            for i, r in enumerate(_fallback_store.records):
                if r.get("chunk_id") == vid or r.get("doc_id") == vid:
                    return {"id": vid, "vector": _fallback_store.vectors[i].tolist(), "meta": r.get("metadata")}
            return None


class Endee:
    def __init__(self, api_key: Optional[str] = None, base_url: Optional[str] = None, timeout: int = 10):
        self.api_key = api_key or DEFAULT_API_KEY
        self.base_url = (base_url or DEFAULT_HOST).rstrip("/")
        self.timeout = timeout
        # enabled when base URL is provided and reachable; if no api key we still allow operations
        self.enabled = True

    def _headers(self):
        h = {"Content-Type": "application/json"}
        if self.api_key:
            h["Authorization"] = f"Bearer {self.api_key}"
        return h

    def set_base_url(self, url: str):
        self.base_url = url.rstrip("/")

    def create_index(self, name: str, dimension: int, sparse_dim: Optional[int] = None, space_type: str = "cosine"):
        if not self.enabled:
            return {"created": name}
        payload = {"name": name, "dimension": dimension, "space_type": space_type}
        if sparse_dim is not None:
            payload["sparse_dim"] = sparse_dim
        url = f"{self.base_url}/indexes"
        resp = requests.post(url, json=payload, headers=self._headers(), timeout=self.timeout)
        resp.raise_for_status()
        return resp.json()

    def delete_index(self, name: str):
        if not self.enabled:
            return {"deleted": name}
        url = f"{self.base_url}/indexes/{name}"
        resp = requests.delete(url, headers=self._headers(), timeout=self.timeout)
        resp.raise_for_status()
        return resp.json()

    def list_indexes(self):
        if not self.enabled:
            return []
        url = f"{self.base_url}/indexes"
        resp = requests.get(url, headers=self._headers(), timeout=self.timeout)
        resp.raise_for_status()
        return resp.json()

    def get_index(self, name: str) -> Index:
        return Index(self, name)

    # Backwards-compatible convenience methods
    def upsert(self, vectors: List[np.ndarray], records: List[Dict], index_name: str = "docusense"):
        idx = self.get_index(index_name)
        # Build vectors in SDK shape
        payload_vectors = []
        for v, r in zip(vectors, records):
            payload_vectors.append({
                "id": f"{r.get('doc_id')}_{r.get('chunk_id')}",
                "vector": np.asarray(v).astype(float).tolist(),
                "meta": {**(r.get("metadata") or {}), "text": r.get("text")},
            })
        return idx.upsert(payload_vectors)

    def query(self, vector: List[float], top_k: int = 5, index_name: str = "docusense"):
        idx = self.get_index(index_name)
        return idx.query(vector=vector, top_k=top_k)


# Default client instance for compatibility with existing code
client = Endee(api_key=DEFAULT_API_KEY, base_url=DEFAULT_HOST)
