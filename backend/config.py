from dataclasses import dataclass

@dataclass(frozen=True)
class RAGCfg:
    HYBRID_TOPK: int = 50          # primera pasada
    RERANK_TOPN: int = 10          # tras cross-encoder
    MIN_RELEVANCE: float = 0.25    # umbral de confianza
    RERANKER_MODEL: str = "BAAI/bge-reranker-v2-m3"  # multilingüe
    YAKE_MAX_PHRASES: int = 20
    YAKE_NGRAM: int = 3            # 1–3 palabras
    ALPHA: float = 0.5             # BM25 (sparse) + vector (dense), híbrido

