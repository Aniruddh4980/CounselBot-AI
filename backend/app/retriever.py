import torch
from dotenv import load_dotenv
load_dotenv()
from qdrant_client import QdrantClient, models
from sentence_transformers import CrossEncoder
from config import ROLE_COLLECTIONS
from langsmith import traceable
from langsmith.run_helpers import get_current_run_tree


COLLECTION_NAME = "veridian_legal_chunks"
DENSE_MODEL = "BAAI/bge-small-en-v1.5"
SPARSE_MODEL = "Qdrant/bm25"
RERANKER_MODEL = "BAAI/bge-reranker-base"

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


@traceable(name="qdrant_hybrid_and_rerank", run_type="retriever")
def hybrid_search_and_rerank(
        query: str,
        role: str,
        matters: list[str],
        prefetch_limit: int = 15,
        fusion_limits: int = 10,
        top_k: int = 3,
        min_score: float = 0.05,
) -> list[dict]:

    access_filter = build_access_filter(role, matters)
    allowed_collections = ROLE_COLLECTIONS.get(role, [])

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
    scored_chunks = []
    candidate_details = []

    if candidates:
        pairs = [(query, pt.payload["text"]) for pt in candidates]
        scores = reranker.predict(pairs)

        for pt, score in zip(candidates, scores):
            score_val = float(score)
            payload = pt.payload or {}

            detail = {
                "point_id": str(pt.id),
                "rrf_score": float(pt.score) if pt.score is not None else None,
                "cross_encoder_score": round(score_val, 4),
                "passed_threshold": score_val >= min_score,
                "source_document": payload.get("source_document"),
                "section_title": payload.get("section_title"),
                "collection": payload.get("collection"),
                "matter_id": payload.get("matter_id"),
                "access_roles": payload.get("access_roles"),
            }
            candidate_details.append(detail)

            if score_val >= min_score:
                scored_chunks.append({
                    "source_document": payload["source_document"],
                    "section_title": payload["section_title"],
                    "collection": payload["collection"],
                    "matter_id": payload["matter_id"],
                    "chunk_type": payload["chunk_type"],
                    "text": payload["text"],
                    "rerank_score": round(score_val, 4),
                })

    scored_chunks.sort(
        key=lambda x: x["rerank_score"],
        reverse=True
    )

    final_chunks = scored_chunks[:top_k]

    run_tree = get_current_run_tree()

    if run_tree:
        run_tree.metadata.update({
            "role": role,
            "matters": matters,
            "allowed_collections": allowed_collections,
            "prefetch_limit": prefetch_limit,
            "fusion_limits": fusion_limits,
            "top_k": top_k,
            "min_score": min_score,
            "raw_candidates_count": len(candidates),
            "above_threshold_count": len(scored_chunks),
            "returned_chunks_count": len(final_chunks),
            "top_cross_encoder_score": max(
                (d["cross_encoder_score"] for d in candidate_details),
                default=None,
            ),
            "candidate_details": candidate_details,
        })

    return final_chunks
