# backend/services/retrieval.py
from __future__ import annotations

import os
from collections import Counter
import regex as re

from config import RAGCfg
from services.text_norm import normalize, tokens, tokens_info
from weaviate_utils import hybrid_search
from services.reranker import rerank

# ----------------------------
# Toggles / parámetros por ENV
# ----------------------------
# 'auto' (defecto): si hay match en encabezados, restringe a esos; si no, no restringe
# 'on'  : siempre exige match en encabezados
# 'off' : nunca exige (solo boost)
HEADER_PIN_MODE = os.getenv("RAG_HEADER_PIN_MODE", "auto").lower()  # 'auto' | 'on' | 'off'

# Umbral DF para filtrar términos genéricos (aparecen en > DF_THRESH de candidatos)
DF_THRESH = float(os.getenv("RAG_DF_THRESHOLD", "0.5"))

# Fallback BM25 si el set final queda flojo
ENABLE_BM25_FALLBACK = os.getenv("RAG_BM25_FALLBACK", "1") == "1"

# Override del peso vectorial del híbrido (BM25 vs embedding)
ALPHA_OVERRIDE = os.getenv("RAG_ALPHA")  # si viene, reemplaza RAGCfg.ALPHA

SECTION_RE = re.compile(r"\b\d+(?:\.\d+){1,}\b")

# ----------------------------
# Utilidades internas
# ----------------------------
def _bags_from_hit(h: dict) -> tuple[str, str, str]:
    heads = normalize(" ".join(h.get("headings_path", [])))
    keys  = normalize(" ".join(h.get("keyphrases", [])))
    text  = normalize(h.get("text", ""))
    return heads, keys, text

def _informative_terms(query: str, cands: list[dict], df_thresh: float) -> tuple[list[str], list[str]]:
    q_tokens = [t for t in tokens_info(query) if len(t) >= 4]
    if not q_tokens:
        return [], []

    docs = []
    for h in cands:
        heads, keys, _ = _bags_from_hit(h)
        docs.append(set(tokens(heads) + tokens(keys)))

    df = Counter()
    for t in q_tokens:
        df[t] = sum(1 for d in docs if t in d)

    n = max(1, len(docs))
    keep = [t for t in q_tokens if (df[t] / n) <= df_thresh]

    bigrams = [" ".join(keep[i:i+2]) for i in range(len(keep)-1)]
    bigrams = [b for b in bigrams if len(b.replace(" ", "")) >= 6]

    return keep, bigrams

def _header_match(h: dict, toks_inf: list[str], bigrams_inf: list[str]) -> bool:
    heads, _, _ = _bags_from_hit(h)  # <<< SOLO encabezados
    if any(bg and (bg in heads) for bg in bigrams_inf):
        return True
    if any(t in heads for t in toks_inf):
        return True
    return False

def _passes_gate(h: dict, toks_inf: list[str], bigrams_inf: list[str], header_first: bool) -> bool:
    heads, keys, text = _bags_from_hit(h)
    if header_first:
        # Modo pin: exige match en encabezados
        return _header_match(h, toks_inf, bigrams_inf)
    # Sin pin: vale encabezado o, si no, keyphrases/texto como último recurso
    if _header_match(h, toks_inf, bigrams_inf):
        return True
    if any(bg and (bg in keys) for bg in bigrams_inf):
        return True
    if any(t in keys for t in toks_inf):
        return True
    return any(t in text for t in toks_inf)

def _boost(h: dict, toks_inf: list[str], bigrams_inf: list[str]) -> float:
    heads, keys, _ = _bags_from_hit(h)
    bonus = 0.0
    # Encabezado (fuerte)
    if any(bg and (bg in heads) for bg in bigrams_inf):
        bonus += 0.25
    if any(t in heads for t in toks_inf):
        bonus += 0.15
    # Keyphrases (suave)
    if any(bg and (bg in keys) for bg in bigrams_inf):
        bonus += 0.08
    if any(t in keys for t in toks_inf):
        bonus += 0.05
    return bonus

def _first_pass(client, query: str, alpha: float, k: int) -> list[dict]:
    resp = hybrid_search(client, query, alpha=alpha, top_k=k)
    out: list[dict] = []
    for o in getattr(resp, "objects", []) or []:
        p = o.properties or {}
        out.append({
            "text": p.get("text", ""),
            "doc_id": p.get("doc_id"),
            "version": p.get("version"),
            "effective_date": p.get("effective_date"),
            "headings_path": p.get("headings_path", []),
            "keyphrases": p.get("keyphrases", []),
            "page_start": p.get("page_start"),
            "page_end": p.get("page_end"),
            "score_sparse_dense": p.get("score_sparse_dense"),
        })
    return out

# ----------------------------
# Entry point
# ----------------------------
def retrieve(client, query: str) -> list[dict]:
    alpha = float(ALPHA_OVERRIDE) if ALPHA_OVERRIDE is not None else RAGCfg.ALPHA

    # 1) Primera pasada híbrida
    cand = _first_pass(client, query, alpha=alpha, k=RAGCfg.HYBRID_TOPK)
    if not cand:
        return []

    # 2) Código de sección explícito (si la query lo trae)
    section_codes = SECTION_RE.findall(query or "")
    if section_codes:
        filtered = []
        for h in cand:
            heads = " ".join(h.get("headings_path", []))
            if any(code in heads for code in section_codes):
                filtered.append(h)
        if filtered:
            cand = filtered

    # 3) Términos informativos dinámicos (quita genéricos por DF)
    toks_inf, bigrams_inf = _informative_terms(query, cand, df_thresh=DF_THRESH)

    # 4) Rerank + boosts (encabezado fuerte, keyphrases suave)
    reranked = rerank(query, cand)[:RAGCfg.RERANK_TOPN]
    for h in reranked:
        h["score"] = (h.get("score") or 0.0) + _boost(h, toks_inf, bigrams_inf)

    # 5) ¿Pin por encabezados?
    any_header_hit = any(_header_match(h, toks_inf, bigrams_inf) for h in reranked)
    if HEADER_PIN_MODE == "on":
        header_first = True
    elif HEADER_PIN_MODE == "off":
        header_first = False
    else:  # 'auto'
        header_first = any_header_hit

    # 6) Gate final
    gated = [h for h in reranked if _passes_gate(h, toks_inf, bigrams_inf, header_first=header_first)]

    # 7) Confianza mínima + fallback BM25 puro
    if (not gated) or (max(h.get("score") or 0.0 for h in gated) < RAGCfg.MIN_RELEVANCE):
        if ENABLE_BM25_FALLBACK:
            clean_q = " ".join(toks_inf) if toks_inf else query
            cand2 = _first_pass(client, clean_q, alpha=0.0, k=RAGCfg.HYBRID_TOPK)
            if cand2:
                toks_inf2, bigrams_inf2 = _informative_terms(query, cand2, df_thresh=DF_THRESH)
                reranked2 = rerank(query, cand2)[:RAGCfg.RERANK_TOPN]
                for h in reranked2:
                    h["score"] = (h.get("score") or 0.0) + _boost(h, toks_inf2, bigrams_inf2)
                any_header_hit2 = any(_header_match(h, toks_inf2, bigrams_inf2) for h in reranked2)
                if HEADER_PIN_MODE == "on":
                    header_first2 = True
                elif HEADER_PIN_MODE == "off":
                    header_first2 = False
                else:
                    header_first2 = any_header_hit2
                gated2 = [h for h in reranked2 if _passes_gate(h, toks_inf2, bigrams_inf2, header_first=header_first2)]
                if gated2:
                    return gated2
        return []

    return gated

