import torch
from qdrant_client import QdrantClient, models
from sentence_transformers import CrossEncoder

COLLECTION_NAME = "veridian_legal_chunks"
DENSE_MODEL = "BAAI/bge-small-en-v1.5"
SPARSE_MODEL = "Qdrant/bm25"
RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"

qdrant = QdrantClient(url="http://localhost:6333")
reranker = CrossEncoder(RERANKER_MODEL, activation_fn=torch.nn.Sigmoid())

# Mix of exact identifiers (where BM25 shines) and paraphrased queries (where dense + rerank shine)
TEST_QUERIES = [
    "What does Clause 12.1 say?",
    "trademark TM-4851122",
    "Section 12A mediation",
    "patent IN 512345",
    "how quickly must a vendor tell us about a data leak?",
    "what is the insider trading pre-clearance threshold?",
]

def search_dense_only(query: str, limit: int = 3):
    res = qdrant.query_points(
        collection_name=COLLECTION_NAME,
        query=models.Document(text=query, model=DENSE_MODEL),
        using="dense",
        limit=limit,
        with_payload=True,
    )
    return [f"{p.payload['source_document']} ({p.payload['section_title']})" for p in res.points]

def search_hybrid(query: str, limit: int = 10):
    res = qdrant.query_points(
        collection_name=COLLECTION_NAME,
        prefetch=[
            models.Prefetch(
                query=models.Document(text=query, model=DENSE_MODEL),
                using="dense",
                limit=15,
            ),
            models.Prefetch(
                query=models.Document(text=query, model=SPARSE_MODEL),
                using="sparse",
                limit=15,
            ),
        ],
        query=models.FusionQuery(fusion=models.Fusion.RRF),
        limit=limit,
        with_payload=True,
    )
    return res.points

def search_hybrid_rerank(query: str, top_k: int = 3):
    candidates = search_hybrid(query, limit=10)
    if not candidates:
        return []
    pairs = [(query, pt.payload["text"]) for pt in candidates]
    scores = reranker.predict(pairs)
    ranked = sorted(
        zip(candidates, scores),
        key=lambda x: float(x[1]),
        reverse=True,
    )
    return [
        f"[{float(score):.3f}] {pt.payload['source_document']} ({pt.payload['section_title']})"
        for pt, score in ranked[:top_k]
    ]

if __name__ == "__main__":
    for q in TEST_QUERIES:
        dense_top3 = search_dense_only(q, limit=3)
        hybrid_pts = search_hybrid(q, limit=3)
        hybrid_top3 = [
            f"{p.payload['source_document']} ({p.payload['section_title']})"
            for p in hybrid_pts
        ]
        rerank_top3 = search_hybrid_rerank(q, top_k=3)

        print(f"\n=== QUERY: {q} ===")
        print("  Dense-Only #1 :", dense_top3[0] if dense_top3 else "None")
        print("  Hybrid #1     :", hybrid_top3[0] if hybrid_top3 else "None")
        print("  Hybrid+Rerank :", rerank_top3[0] if rerank_top3 else "None")