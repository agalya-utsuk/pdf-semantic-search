import argparse
import os
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path

from sqlalchemy import func

from app.core.database import DBSession
from app.models.content_block import ContentBlock
from app.models.document import Document
from app.models.page import Page
from app.models.semantic_chunk import SemanticChunk
from app.services.chunking.semantic_chunking_service import run_semantic_chunking
from app.services.pdf_ingestion.ingest_service import ingest_pdf


@contextmanager
def _temporary_env(updates: dict[str, str]):
    previous: dict[str, str | None] = {}
    try:
        for key, value in updates.items():
            previous[key] = os.getenv(key)
            os.environ[key] = value
        yield
    finally:
        for key, old_value in previous.items():
            if old_value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = old_value


def _latest_document_id(source_path: str, document_name: str, document_type: str) -> str:
    db = DBSession()
    try:
        document = (
            db.query(Document)
            .filter(Document.source_path == source_path)
            .filter(Document.document_name == document_name)
            .filter(Document.document_type == document_type)
            .order_by(Document.created_at.desc())
            .first()
        )
        if not document:
            raise RuntimeError("Could not locate ingested document row.")
        return str(document.id)
    finally:
        db.close()


def _count_content_blocks_by_type(document_id: str) -> dict[str, int]:
    db = DBSession()
    try:
        rows = (
            db.query(ContentBlock.block_type, func.count(ContentBlock.id))
            .join(Page, Page.id == ContentBlock.page_id)
            .filter(Page.document_id == document_id)
            .group_by(ContentBlock.block_type)
            .all()
        )
        return {block_type: int(count) for block_type, count in rows}
    finally:
        db.close()


def _count_chunks(document_id: str) -> int:
    db = DBSession()
    try:
        return int(
            db.query(func.count(SemanticChunk.id))
            .filter(SemanticChunk.document_id == document_id)
            .scalar()
            or 0
        )
    finally:
        db.close()


def _run_variant(
    *,
    pdf_path: str,
    document_name: str,
    document_type: str,
    discipline: str,
    authority_level: int,
    enable_image_ocr: bool,
    enable_ocr_in_search: bool,
) -> dict[str, object]:
    with _temporary_env(
        {
            "ENABLE_IMAGE_OCR": "true" if enable_image_ocr else "false",
            "ENABLE_OCR_IN_SEARCH": "true" if enable_ocr_in_search else "false",
        }
    ):
        ingest_pdf(
            pdf_path=pdf_path,
            document_name=document_name,
            document_type=document_type,
            discipline=discipline,
            priority=authority_level,
        )
        document_id = _latest_document_id(pdf_path, document_name, document_type)
        run_semantic_chunking(document_id)

    block_counts = _count_content_blocks_by_type(document_id)
    chunk_count = _count_chunks(document_id)
    return {
        "document_id": document_id,
        "block_counts": block_counts,
        "chunk_count": chunk_count,
        "enable_image_ocr": enable_image_ocr,
        "enable_ocr_in_search": enable_ocr_in_search,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Smoke-test OCR rollout safety by comparing baseline indexing with OCR-enabled variants."
        )
    )
    parser.add_argument("pdf_path", help="Path to PDF")
    parser.add_argument("document_name", help="Base document name")
    parser.add_argument("document_type", help="Document type, e.g. DRAWING")
    parser.add_argument("discipline", help="Discipline, e.g. ELECTRICAL")
    parser.add_argument("authority_level", type=int, help="Authority level integer")
    parser.add_argument(
        "--expect-ocr-text",
        action="store_true",
        help="Fail if OCR_TEXT blocks are not produced when OCR ingestion is enabled.",
    )
    args = parser.parse_args()

    if not Path(args.pdf_path).exists():
        raise FileNotFoundError(f"PDF not found: {args.pdf_path}")

    stamp = datetime.utcnow().strftime("%Y%m%d%H%M%S")
    base_name = f"{args.document_name} [baseline {stamp}]"
    ocr_name = f"{args.document_name} [ocr-ingest {stamp}]"
    ocr_index_name = f"{args.document_name} [ocr-index {stamp}]"

    print("Running baseline (OCR off, OCR-in-search off)...")
    baseline = _run_variant(
        pdf_path=args.pdf_path,
        document_name=base_name,
        document_type=args.document_type,
        discipline=args.discipline,
        authority_level=args.authority_level,
        enable_image_ocr=False,
        enable_ocr_in_search=False,
    )

    print("Running OCR ingest only (OCR on, OCR-in-search off)...")
    ocr_ingest_only = _run_variant(
        pdf_path=args.pdf_path,
        document_name=ocr_name,
        document_type=args.document_type,
        discipline=args.discipline,
        authority_level=args.authority_level,
        enable_image_ocr=True,
        enable_ocr_in_search=False,
    )

    print("Running OCR ingest + indexing (OCR on, OCR-in-search on)...")
    ocr_indexed = _run_variant(
        pdf_path=args.pdf_path,
        document_name=ocr_index_name,
        document_type=args.document_type,
        discipline=args.discipline,
        authority_level=args.authority_level,
        enable_image_ocr=True,
        enable_ocr_in_search=True,
    )

    base_chunks = int(baseline["chunk_count"])
    ingest_chunks = int(ocr_ingest_only["chunk_count"])
    indexed_chunks = int(ocr_indexed["chunk_count"])

    base_blocks = baseline["block_counts"]
    ingest_blocks = ocr_ingest_only["block_counts"]
    indexed_blocks = ocr_indexed["block_counts"]
    ocr_text_count = int(ingest_blocks.get("OCR_TEXT", 0))

    print("\n=== Results ===")
    print(f"Baseline chunks: {base_chunks}")
    print(f"OCR ingest-only chunks: {ingest_chunks}")
    print(f"OCR indexed chunks: {indexed_chunks}")
    print(f"Baseline blocks: {base_blocks}")
    print(f"OCR ingest-only blocks: {ingest_blocks}")
    print(f"OCR indexed blocks: {indexed_blocks}")

    failures: list[str] = []
    if ingest_chunks != base_chunks:
        failures.append(
            "Regression risk: chunk count changed when OCR was enabled but OCR indexing was disabled."
        )
    if indexed_chunks < base_chunks:
        failures.append("Unexpected: OCR-indexed chunk count is lower than baseline.")
    if args.expect_ocr_text and ocr_text_count <= 0:
        failures.append("Expected OCR_TEXT blocks, but none were stored.")

    if failures:
        print("\nSmoke test FAILED:")
        for failure in failures:
            print(f"- {failure}")
        raise SystemExit(1)

    print("\nSmoke test PASSED.")
    print("- Existing behavior stayed stable in OCR ingest-only mode.")
    print("- OCR-indexed mode did not reduce chunk coverage.")


if __name__ == "__main__":
    main()
