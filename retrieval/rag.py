from typing import List

def build_rag_prompt(retrieved_chunks: List[dict], question: str) -> str:
    context = "\n---\n".join([c.get("text", "") for c in retrieved_chunks])
    prompt = f"Use the context to answer the question. Context:\n{context}\n\nQuestion: {question}\nAnswer concisely and cite sources."
    return prompt
