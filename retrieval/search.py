from typing import List
import numpy as np
from embeddings.embedder import Embedder
from vector_store.endee_client import client as endee_client


class Retriever:
    def __init__(self, embedder: Embedder):
        self.embedder = embedder

    def search(self, query: str, top_k: int = 5) -> List[dict]:
        qv = self.embedder.encode_query(query)
        results = endee_client.query(qv, top_k=top_k)
        return results
