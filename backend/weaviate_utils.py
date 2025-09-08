# backend/weaviate_utils.py
import os
from weaviate import WeaviateClient
from weaviate.connect import ConnectionParams
from weaviate.classes.config import Property, DataType, Configure, VectorDistances
from weaviate.classes.query import MetadataQuery

CLASS_NAME = "DocumentChunk"

def get_client() -> WeaviateClient:
    http_url = os.getenv("WEAVIATE_URL", "http://weaviate:8080")
    grpc_port = int(os.getenv("WEAVIATE_GRPC_PORT", "50051"))
    client = WeaviateClient(
        connection_params=ConnectionParams.from_url(http_url, grpc_port=grpc_port)
    )
    client.connect()
    return client

def ensure_schema(client: WeaviateClient) -> None:
    """
    Crea la colección si no existe.
    Compatible tanto si list_all() devuelve lista de nombres como dict/config.
    """
    # 1) Atajo si tu cliente soporta exists()
    try:
        if client.collections.exists(CLASS_NAME):
            return
    except Exception:
        pass  # seguimos con el chequeo genérico

    # 2) Chequeo genérico robusto
    names = client.collections.list_all()
    if isinstance(names, dict):
        existing = set(names.keys())
    elif isinstance(names, list):
        existing = set(names)
    else:
        try:
            existing = {c.name for c in names}  # por si fueran objetos
        except Exception:
            existing = set()

    if CLASS_NAME in existing:
        return

    # 3) Crear colección (mantengo tu config actual)
    props = [
        Property(name="text",               data_type=DataType.TEXT,       index_searchable=True),
        Property(name="doc_id",             data_type=DataType.TEXT,       index_filterable=True, index_searchable=True),
        Property(name="version",            data_type=DataType.TEXT,       index_filterable=True),
        Property(name="effective_date",     data_type=DataType.TEXT,       index_filterable=True),
        Property(name="headings_path",      data_type=DataType.TEXT_ARRAY, index_filterable=True, index_searchable=True),
        Property(name="keyphrases",         data_type=DataType.TEXT_ARRAY, index_filterable=True, index_searchable=True),
        Property(name="page_start",         data_type=DataType.NUMBER,     index_filterable=True),
        Property(name="page_end",           data_type=DataType.NUMBER,     index_filterable=True),
        Property(name="score_sparse_dense", data_type=DataType.NUMBER),
    ]

    client.collections.create(
        name=CLASS_NAME,
        properties=props,
        vectorizer_config=Configure.Vectorizer.text2vec_transformers(),
        vector_index_config=Configure.VectorIndex.hnsw(distance_metric=VectorDistances.COSINE),
    )

def hybrid_search(client: WeaviateClient, query: str, alpha: float, top_k: int):
    """Búsqueda híbrida (BM25 + vector) con score en metadata."""
    coll = client.collections.get(CLASS_NAME)
    return coll.query.hybrid(
        query=query,
        alpha=alpha,
        limit=top_k,
        return_metadata=MetadataQuery(score=True),
    )

