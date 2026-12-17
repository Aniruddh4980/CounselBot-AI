import json
import uuid
from pathlib import Path
from transformers import AutoTokenizer
from docling.document_converter import DocumentConverter
from docling.chunking import HybridChunker
from docling_core.transforms.chunker.tokenizer.huggingface import HuggingFaceTokenizer
from qdrant_client import QdrantClient, models

root_dir = Path(__file__).resolve().parents[2]
DATA_DIR = root_dir / "veridian_legal_dataset"
DENSE_MODEL = "BAAI/bge-small-en-v1.5"
SPARSE_MODEL = "Qdrant/bm25"
client = QdrantClient(url="http://localhost:6333")
COLLECTION_NAME = "veridian_legal_chunks"

if not client.collection_exists(COLLECTION_NAME):
    client.create_collection(
        collection_name=COLLECTION_NAME,
        vectors_config={
            "dense": models.VectorParams(
                size=384,
                distance=models.Distance.COSINE,
            )
        },
        sparse_vectors_config={
            "sparse": models.SparseVectorParams(
                modifier=models.Modifier.IDF,
            )
        }
    )
    print("Collection created.")
else:
    print("Collection already exists.")

# Create keyword payload indexes for fast, strict RBAC + matter filtering
for field in ["collection", "access_roles", "matter_id"]:
    client.create_payload_index(
        collection_name=COLLECTION_NAME,
        field_name=field,
        field_schema=models.PayloadSchemaType.KEYWORD,
    )

# 1. Initialize Docling converter & tokenizer-aligned HybridChunker
converter = DocumentConverter()
hf_tokenizer = HuggingFaceTokenizer(
    tokenizer=AutoTokenizer.from_pretrained(DENSE_MODEL),
    max_tokens=512,
)
chunker = HybridChunker(tokenizer=hf_tokenizer, merge_peers=True)

def detect_chunk_type(chunk) -> str:
    """Map Docling doc_item labels to the required schema: text, table, heading, code."""
    labels = {getattr(item, "label", "") for item in getattr(chunk.meta, "doc_items", [])}
    if "table" in labels:
        return "table"
    if "code" in labels:
        return "code"
    if labels and labels.issubset({"section_header", "title"}):
        return "heading"
    return "text"

# 2. Load manifest.json and iterate over all 19 documents
with open(DATA_DIR / "manifest.json", "r", encoding="utf-8") as f:
    manifest = json.load(f)

points = []

for entry in manifest:
    file_path = DATA_DIR / entry["path"]
    print(f"Parsing {entry['doc_id']}: "
          f"{entry['source_document']}..."
    )

    doc = converter.convert(source=str(file_path)).document

    for idx, chunk in enumerate(chunker.chunk(dl_doc=doc)):
        contextualized_text = chunker.contextualize(chunk=chunk).strip()
        if not contextualized_text:
            continue

        headings = getattr(chunk.meta, "headings", None) or []
        section_title = " > ".join(headings) if headings else "General"

        point_id = str(uuid.uuid5(uuid.NAMESPACE_DNS, f"{entry['doc_id']}_{idx}"))

        points.append(
            models.PointStruct(
                id=point_id,
                vector={
                    "dense": models.Document(text=contextualized_text, model=DENSE_MODEL),
                    "sparse": models.Document(text=contextualized_text, model=SPARSE_MODEL),
                },
                payload={
                    "source_document": entry['source_document'],
                    "collection": entry['collection'],
                    "access_roles": entry['access_roles'],
                    "matter_id": entry["matter_id"],
                    "section_title": section_title,
                    "chunk_type": detect_chunk_type(chunk),
                    "text": contextualized_text,
                }
            )
        )
        
print(f"Prepared {len(points)} chunks across {len(manifest)} documents.")

BATCH_SIZE = 32
for i in range(0, len(points), BATCH_SIZE):
    batch = points[i : i + BATCH_SIZE]
    client.upsert(collection_name=COLLECTION_NAME, points=batch)
    print(f'Upserted {min(i + BATCH_SIZE, len(points))}/{len(points)} chunks')

print("Ingestion complete!")