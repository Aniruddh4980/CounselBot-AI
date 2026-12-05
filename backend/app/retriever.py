import torch
from qdrant_client import QdrantClient, models
from sentence_transformers import CrossEncoder
from config import ROLE_COLLECTIONS


COLLECTION_NAME = "veridian_legal_chunks"
DENSE_MODEL = "BAAI/bge-small-en-v1.5"
SPARSE_MODEL = "Qdrant/bm25"
RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"

qdrant = QdrantClient(url="http://localhost:6333")
reranker = CrossEncoder(RERANKER_MODEL, activation_fn=torch.nn.Sigmoid())

def build_access_filter(role: str, matters: list[str]) -> models.Filter:
    """Enforces Role + Collection + Matter (Ethical Wall) at the Qdrant query level."""
    allowed_collections = ROLE_COLLECTIONS.get(role, [])

    must_conditions = [
        models.FieldCondition(
            key="collection",
            match=models.MatchAny(any=allowed_collections),
        ),
        models.FieldCondition(
            key="access_roles",
            match=models.MatchValue(value=role)
        ),
    ] 

    # Unless user has wildcard "*", restrict to "NONE" + explicitly assigned matters
    if "*" not in matters:
        allowed_matter_ids = ["NONE"] + list(matters)
        must_conditions.append(
            models.FieldCondition(
                key="matter_id",
                match=models.MatchAny(any=allowed_matter_ids),
            )
        )

    return models.Filter(must=must_conditions)

def hybrid_search_and_rerank(
        query: str,
        role: str,
        matters: list[str],
        prefetch_limit: int = 15,
        fusion_limits: int = 10,
        top_k: int = 3,
        min_score: float = 0.05,
) -> list[dict]:
    """
    1. Runs Dense + BM25 Sparse search in a single Qdrant query with per-branch RBAC + Matter filters.
    2. Fuses results via Reciprocal Rank Fusion (RRF) (top-10).
    3. Reranks with CrossEncoder and returns top-3 chunks abive min-score. 
    """
    access_filter = build_access_filter(role, matters)

    response = qdrant.query_points(
        collection_name=COLLECTION_NAME,
        prefetch=[
            models.Prefetch(
                query=models.Document(text=query, model=DENSE_MODEL),
                using="dense",
                filter=access_filter,
                limit=prefetch_limit,
            ),
            models.Prefetch(
                    query=models.Document(text=query, model=SPARSE_MODEL),
                    using="sparse",
                    filter=access_filter,
                    limit=prefetch_limit,
            )
        ],
        query=models.FusionQuery(fusion=models.Fusion.RRF),
        limit=fusion_limits,
        with_payload=True,
    )

    candidates = response.points
    if not candidates:
        return[]

    # Cross-encoder joint scoring: (query, chunk_text)
    pairs = [(query, pt.payload["text"]) for pt in candidates]
    scores = reranker.predict(pairs)

    # Attach scores, sort descending, and filter weak matches
    scored_chunks = []
    for pt, score in zip(candidates, scores):
        score_val = float(score)
        if score_val >= min_score:
            scored_chunks.append({
                "source_document": pt.payload["source_document"],
                "section_title": pt.payload["section_title"],
                "collection": pt.payload["collection"],
                "matter_id": pt.payload["matter_id"],
                "chunk_type": pt.payload["chunk_type"],
                "text": pt.payload["text"],
                "rerank_score": round(score_val, 4),
            })

    scored_chunks.sort(key=lambda x: x["rerank_score"], reverse=True)
    return scored_chunks[:top_k]