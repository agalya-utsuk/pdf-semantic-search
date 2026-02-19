import sys
from pathlib import Path

from app.core.database import DBSession
from app.models.document import Document
from app.services.chunking.semantic_chunking_service import run_semantic_chunking
from app.services.embedding.embedding_service import generate_chunk_embeddings
from app.services.pdf_ingestion.ingest_service import ingest_pdf


def _fetch_ingested_document_id(
    pdf_path: str,
    document_name: str,
    document_type: str,
) -> str:
    db = DBSession()
    try:
        document = (
            db.query(Document)
            .filter(Document.source_path == pdf_path)
            .filter(Document.document_name == document_name)
            .filter(Document.document_type == document_type)
            .order_by(Document.created_at.desc())
            .first()
        )
        if not document:
            raise RuntimeError("Document ingestion completed but no matching row was found.")
        return str(document.id)
    finally:
        db.close()


def run_pipeline(
    pdf_path: str,
    document_name: str,
    document_type: str,
    discipline: str,
    authority_level: int,
) -> None:
    print("Starting PDF semantic ingestion pipeline")
    print(f"PDF: {pdf_path}")

    print("Step 1/3: ingesting PDF")
    document_id = ingest_pdf(
        pdf_path=pdf_path,
        document_name=document_name,
        document_type=document_type,
        discipline=discipline,
        priority=authority_level,
    )
    if not document_id:
        document_id = _fetch_ingested_document_id(pdf_path, document_name, document_type)
    print(f"Ingestion complete. document_id={document_id}")

    print("Step 2/3: semantic chunking")
    run_semantic_chunking(document_id)
    print("Chunking complete")

    print("Step 3/3: embedding generation")
    generate_chunk_embeddings()
    print("Embedding generation complete")
    print("Pipeline completed successfully")


if __name__ == "__main__":
    if len(sys.argv) != 6:
        print(
            "Usage:\n"
            "python3 -m scripts.run_full_pipeline "
            "<pdf_path> <document_name> <document_type> <discipline> <authority_level>"
        )
        sys.exit(1)

    pdf_path = sys.argv[1]
    document_name = sys.argv[2]
    document_type = sys.argv[3]
    discipline = sys.argv[4]
    authority_level = int(sys.argv[5])

    if not Path(pdf_path).exists():
        print(f"PDF not found: {pdf_path}")
        sys.exit(1)

    run_pipeline(
        pdf_path=pdf_path,
        document_name=document_name,
        document_type=document_type,
        discipline=discipline,
        authority_level=authority_level,
    )
