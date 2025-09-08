# backend/main.py

import io
import os
import time
from typing import List, Optional, Dict, Any

from fastapi import FastAPI, UploadFile, File, BackgroundTasks
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from contextlib import asynccontextmanager

from dotenv import load_dotenv
from PyPDF2 import PdfReader

# Project imports
from config import RAGCfg
from weaviate_utils import get_client, ensure_schema, CLASS_NAME
from services import chunking
from services.keyphrases import extract_keyphrases
from services.retrieval import retrieve
from services.generation import generate
from services.llms import preload_embedding_model, llm as chat_llm
from utils import extract_metadata_from_filename

# -----------------------------------------------------------------------------
# Basic logging
# -----------------------------------------------------------------------------
import logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s"
)
logger = logging.getLogger("backend")

load_dotenv()

# -----------------------------------------------------------------------------
# Helpers
# -----------------------------------------------------------------------------
def _llm_call(prompt: str) -> str:
    """
    Adapter to call LangChain's ChatOllama and return a plain string.
    """
    try:
        response = chat_llm.invoke(prompt)
        if hasattr(response, "content"):
            return (response.content or "").strip()
        return str(response).strip()
    except Exception as e:
        logger.error(f"Ollama error: {e}")
        return "NO-ANSWER"

def _pdf_pages_from_upload(file: UploadFile) -> List[str]:
    """
    Extract text for each page from an uploaded PDF.
    """
    raw = file.file.read()
    reader = PdfReader(io.BytesIO(raw))
    pages: List[str] = []
    for p in reader.pages:
        try:
            pages.append(p.extract_text() or "")
        except Exception:
            pages.append("")
    return pages

def _insert_chunks(client, chunks: List[Dict[str, Any]]) -> int:
    """
    Insert prepared chunks into Weaviate.
    """
    coll = client.collections.get(CLASS_NAME)
    inserted = 0
    for ch in chunks:
        try:
            coll.data.insert(ch)
            inserted += 1
        except Exception as e:
            logger.warning(f"Failed inserting chunk (doc_id={ch.get('doc_id')}): {e}")
    return inserted

# -----------------------------------------------------------------------------
# FastAPI app with lifespan
# -----------------------------------------------------------------------------
@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Startup: connect Weaviate, ensure schema, preload embeddings.
    """
    logger.info("Starting RAG backend...")
    t0 = time.time()
    try:
        # Connect & ensure schema
        client = get_client()
        ensure_schema(client)
        client.close()
    except Exception as e:
        logger.error(f"Weaviate init error (ignored at startup, will retry per-request): {e}")

    # Preload embedding model (for reranker fallback or other modules)
    try:
        preload_embedding_model()
    except Exception as e:
        logger.warning(f"Embedding preload warning: {e}")
    logger.info(f"Startup completed in {time.time() - t0:.2f}s")
    yield
    logger.info("Shutting down RAG backend...")

app = FastAPI(lifespan=lifespan, title="Offline RAG (ES)")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# -----------------------------------------------------------------------------
# Schemas
# -----------------------------------------------------------------------------
class IngestResponse(BaseModel):
    files: List[Dict[str, Any]]
    total_chunks: int
    success: bool

class QueryRequest(BaseModel):
    query: str

class QueryResponse(BaseModel):
    answer: str
    sources: List[Dict[str, Any]]

# -----------------------------------------------------------------------------
# Endpoints
# -----------------------------------------------------------------------------
@app.get("/health")
def health():
    return {"status": "ok"}

@app.get("/inspect")
def inspect():
    """
    Returns collection info and a small sample.
    """
    try:
        client = get_client()
        ensure_schema(client)
        coll = client.collections.get(CLASS_NAME)

        # Count
        total = 0
        try:
            agg = coll.aggregate.over_all(total_count=True)
            total = getattr(agg, "total_count", 0) if agg else 0
        except Exception as e:
            logger.warning(f"Aggregate count failed: {e}")

        # Sample 3 objects
        sample: List[Dict[str, Any]] = []
        try:
            result = coll.query.hybrid(query="*", alpha=0.0, limit=3)
            if getattr(result, "objects", None):
                for o in result.objects:
                    p = o.properties or {}
                    sample.append(
                        {
                            "text": p.get("text", "")[:240],
                            "headings_path": p.get("headings_path", []),
                            "page_start": p.get("page_start"),
                            "page_end": p.get("page_end"),
                            "doc_id": p.get("doc_id"),
                        }
                    )
        except Exception as e:
            logger.warning(f"Sample query failed: {e}")

        client.close()
        return {"collection": CLASS_NAME, "count": int(total), "sample": sample}

    except Exception as e:
        return JSONResponse(status_code=500, content={"error": str(e)})

@app.post("/ingest", response_model=IngestResponse)
def ingest(files: List[UploadFile] = File(...), background_tasks: BackgroundTasks = None):
    """
    Ingest one or more PDFs. Splits by section and paragraphs, creates keyphrases,
    and inserts chunks into Weaviate.
    """
    if not files:
        return JSONResponse(status_code=400, content={"error": "No files provided"})

    try:
        client = get_client()
        ensure_schema(client)
        coll = client.collections.get(CLASS_NAME)
    except Exception as e:
        logger.error(f"Weaviate connection error: {e}")
        return JSONResponse(status_code=500, content={"error": f"Weaviate connection error: {e}"})

    total_chunks = 0
    files_info: List[Dict[str, Any]] = []

    for f in files:
        try:
            meta = extract_metadata_from_filename(f.filename)
        except Exception:
            meta = {"doc_id": f.filename.split(".")[0], "version": "unknown", "effective_date": "unknown"}

        try:
            pages = _pdf_pages_from_upload(f)
            sections = chunking.split_pages_to_sections(pages)

            prepared: List[Dict[str, Any]] = []
            for sec in sections:
                for text, m in chunking.paragraph_chunks(sec):
                    kps = extract_keyphrases(text, RAGCfg.YAKE_MAX_PHRASES, RAGCfg.YAKE_NGRAM)
                    prepared.append(
                        {
                            "text": text,
                            "doc_id": meta.get("doc_id"),
                            "version": meta.get("version", "unknown"),
                            "effective_date": meta.get("effective_date", "unknown"),
                            "page_start": m.get("page_start"),
                            "page_end": m.get("page_end"),
                            "headings_path": m.get("headings_path", []),
                            "keyphrases": kps,
                        }
                    )

            inserted = _insert_chunks(client, prepared)
            total_chunks += inserted
            files_info.append(
                {
                    "file": f.filename,
                    "pages": len(pages),
                    "sections": len(sections),
                    "chunks_inserted": inserted,
                    "doc_id": meta.get("doc_id"),
                    "version": meta.get("version"),
                    "effective_date": meta.get("effective_date"),
                }
            )

        except Exception as e:
            logger.error(f"Ingest error for {f.filename}: {e}")
            files_info.append({"file": f.filename, "error": str(e), "chunks_inserted": 0})

    try:
        client.close()
    except Exception:
        pass

    return {
        "files": files_info,
        "total_chunks": total_chunks,
        "success": True
    }

@app.post("/query", response_model=QueryResponse)
def query(req: QueryRequest):
    """
    Hybrid retrieve → rerank → generate.
    """
    q = (req.query or "").strip()
    if not q:
        return JSONResponse(status_code=400, content={"error": "Empty query"})

    try:
        client = get_client()
        ensure_schema(client)
    except Exception as e:
        logger.error(f"Weaviate connection error: {e}")
        return JSONResponse(status_code=500, content={"error": f"Weaviate connection error: {e}"})

    try:
        hits = retrieve(client, q)
    except Exception as e:
        client.close()
        logger.error(f"Retrieval error: {e}")
        return JSONResponse(status_code=500, content={"error": f"Retrieval error: {e}"})

    # Generate answer anchored on provided context
    try:
        answer = generate(_llm_call, q, hits)
    except Exception as e:
        logger.error(f"Generation error: {e}")
        answer = "NO-ANSWER"

    try:
        client.close()
    except Exception:
        pass

    # Prepare sources (shortened texts)
    sources = []
    for h in hits[:5]:
        sources.append(
            {
                "text": (h.get("text", "") or "")[:1200],
                "headings_path": h.get("headings_path", []),
                "page_start": h.get("page_start"),
                "page_end": h.get("page_end"),
                "doc_id": h.get("doc_id"),
                "score": h.get("score"),
                "score_sparse_dense": h.get("score_sparse_dense"),
            }
        )

    return {"answer": answer, "sources": sources}

@app.post("/clear")
def clear(target: Optional[str] = None):
    """
    Drop collections. If target is None or 'all', delete ALL collections.
    """
    deleted: List[str] = []
    errors: List[str] = []
    try:
        client = get_client()
        # Determine names robustly across client versions
        names = client.collections.list_all()
        if isinstance(names, dict):
            coll_names = list(names.keys())
        elif isinstance(names, list):
            coll_names = list(names)
        else:
            try:
                coll_names = [c.name for c in names]
            except Exception:
                coll_names = []

        for name in coll_names:
            if target and target != "all" and name != target:
                continue
            try:
                client.collections.delete(name)
                deleted.append(name)
            except Exception as e:
                errors.append(f"{name}: {e}")

        client.close()
        return {"deleted": deleted, "errors": errors}

    except Exception as e:
        return JSONResponse(status_code=500, content={"error": str(e), "deleted": deleted, "errors": errors})

