from sentence_transformers import SentenceTransformer
import numpy as np


class Embedder:
    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        self.model = SentenceTransformer(model_name)

    def encode(self, texts, batch_size: int = 32):
        emb = self.model.encode(list(texts), batch_size=batch_size, normalize_embeddings=True)
        return np.array(emb)

    def encode_query(self, text: str):
        vec = self.model.encode([text], normalize_embeddings=True)
        return np.array(vec[0])
