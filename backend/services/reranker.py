import os, numpy as np
from services.llms import HFEmbeddings
from config import RAGCfg

def _cosine(a, b):
    a = np.asarray(a); b = np.asarray(b)
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-9))

def rerank(query: str, candidates: list[dict]) -> list[dict]:
    if os.getenv("RAG_DISABLE_RERANKER", "0") == "1":
        return candidates  # sin rerank adicional

    qv = HFEmbeddings.embed_query(query)
    cvs = HFEmbeddings.embed_documents([c["text"] for c in candidates])
    scored = [{**c, "score": _cosine(qv, v)} for c, v in zip(candidates, cvs)]
    scored.sort(key=lambda x: x["score"], reverse=True)
    return scored
