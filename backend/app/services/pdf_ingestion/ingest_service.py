from app.core.database import DBSession
from app.models.document import Document
from app.models.page import Page
from app.models.content_block import ContentBlock
from app.models.section import Section

from .pdf_loader import load_pdf, detect_page_type
from .text_extractor import extract_text_blocks
from .table_extractor import extract_tables
from .image_extractor import extract_images
from .ocr_extractor import extract_page_ocr_text
from .section_detector import detect_section
from app.services.storage.file_index_store import (
    is_file_based_mode_enabled,
    write_ingestion_artifacts,
)

import uuid
import hashlib
import logging
import os
from datetime import datetime, date

logger = logging.getLogger("uvicorn.error")


def _sanitize_text(value: str) -> str:
    return value.replace("\x00", "")


def _env_flag(name: str, default: bool = False) -> bool:
    value = os.getenv(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


def _env_int(name: str, default: int) -> int:
    value = os.getenv(name)
    if value is None:
        return default
    try:
        return int(value)
    except ValueError:
        logger.warning("ingest_pdf: invalid int for %s='%s'; using %s", name, value, default)
        return default


def _env_float(name: str, default: float) -> float:
    value = os.getenv(name)
    if value is None:
        return default
    try:
        return float(value)
    except ValueError:
        logger.warning("ingest_pdf: invalid float for %s='%s'; using %s", name, value, default)
        return default


def ingest_pdf(
        pdf_path: str,
        document_name: str,
        document_type: str,
        discipline: str,
        priority: int,
        revision: str = "INITIAL",
        issue_date: date | None = None
):
    if is_file_based_mode_enabled():
        return _ingest_pdf_file_based(
            pdf_path=pdf_path,
            document_name=document_name,
            document_type=document_type,
            discipline=discipline,
            priority=priority,
            revision=revision,
            issue_date=issue_date,
        )

    db = DBSession()
    pdf = None
    try:
        pdf = load_pdf(pdf_path)
        resolved_issue_date = issue_date or date.today()
        enable_image_ocr = _env_flag("ENABLE_IMAGE_OCR", False)
        ocr_dpi = _env_int("OCR_DPI", 220)
        ocr_min_confidence = _env_float("OCR_MIN_CONFIDENCE", 45.0)
        ocr_max_chars = _env_int("OCR_MAX_CHARS_PER_PAGE", 6000)
        with open(pdf_path, "rb") as pdf_file:
            checksum = hashlib.sha256(pdf_file.read()).hexdigest()

        document = Document(
            id=uuid.uuid4(),
            document_name=document_name,
            document_type=document_type,
            discipline=discipline,
            revision=revision,
            issue_date=resolved_issue_date,
            governing_priority=priority,
            source_path=pdf_path,
            checksum=checksum,
            created_at=datetime.utcnow(),
            updated_at=datetime.utcnow()
        )

        db.add(document)
        # Persist parent row order within the transaction so dependent inserts
        # (pages/content blocks) satisfy foreign keys under bulk flush.
        db.flush()

        for page_number, page in enumerate(pdf, start=1):
            page_type = detect_page_type(page)

            db_page = Page(
                id=uuid.uuid4(),
                document_id=document.id,
                page_number=page_number,
                width=page.rect.width,
                height=page.rect.height,
                page_type=page_type
            )

            db.add(db_page)
            db.flush()

            # --- TEXT BLOCKS ---
            for block in extract_text_blocks(page):
                block_text = _sanitize_text(block["text"])
                section_info = detect_section(block_text, block["font_size"])

                if section_info:
                    current_section = Section(
                        id=uuid.uuid4(),
                        document_id=document.id,
                        section_code=section_info["section_code"],
                        section_title=section_info["section_title"],
                        section_type="SECTION"
                    )
                    db.add(current_section)
                    db.flush()

                db.add(ContentBlock(
                    id=uuid.uuid4(),
                    page_id=db_page.id,
                    block_type="PARAGRAPH",
                    text=block_text,
                    bbox=block["bbox"],
                    font_size=block["font_size"],
                    confidence=block["confidence"]
                ))

            # --- TABLES ---
            for table_text in extract_tables(pdf_path, page_number):
                db.add(ContentBlock(
                    id=uuid.uuid4(),
                    page_id=db_page.id,
                    block_type="TABLE",
                    text=_sanitize_text(table_text),
                    bbox={},
                    font_size=0.0,
                    confidence=0.95
                ))

            # --- IMAGES ---
            for img in extract_images(page):
                db.add(ContentBlock(
                    id=uuid.uuid4(),
                    page_id=db_page.id,
                    block_type="IMAGE",
                    text=_sanitize_text(str(img["meta"])),
                    bbox={},
                    font_size=0.0,
                    confidence=1.0
                ))

            # --- OPTIONAL PAGE OCR ---
            # Default OFF to avoid changing existing ingestion/search behavior.
            # When enabled, OCR text is stored separately and only affects search
            # if chunking is also configured to include OCR blocks.
            if enable_image_ocr:
                ocr_result = extract_page_ocr_text(
                    page,
                    dpi=ocr_dpi,
                    min_confidence=ocr_min_confidence,
                    max_chars=ocr_max_chars,
                )
                if ocr_result and ocr_result.get("text"):
                    db.add(ContentBlock(
                        id=uuid.uuid4(),
                        page_id=db_page.id,
                        block_type="OCR_TEXT",
                        text=_sanitize_text(ocr_result["text"]),
                        bbox=ocr_result.get("bbox", {}),
                        font_size=0.0,
                        confidence=float(ocr_result.get("confidence", 0.0)),
                    ))
                else:
                    logger.debug(
                        "ingest_pdf: OCR enabled but no usable OCR text extracted | page=%s",
                        page_number,
                    )

        # Single atomic commit for the full ingestion run.
        db.commit()
        return str(document.id)
    except Exception:
        db.rollback()
        logger.exception(
            "ingest_pdf: failed | path=%s | document_name=%s | document_type=%s",
            pdf_path,
            document_name,
            document_type,
        )
        raise
    finally:
        if pdf is not None:
            pdf.close()
        db.close()


def _ingest_pdf_file_based(
    *,
    pdf_path: str,
    document_name: str,
    document_type: str,
    discipline: str,
    priority: int,
    revision: str,
    issue_date: date | None,
) -> str:
    pdf = None
    try:
        pdf = load_pdf(pdf_path)
        resolved_issue_date = issue_date or date.today()
        enable_image_ocr = _env_flag("ENABLE_IMAGE_OCR", False)
        ocr_dpi = _env_int("OCR_DPI", 220)
        ocr_min_confidence = _env_float("OCR_MIN_CONFIDENCE", 45.0)
        ocr_max_chars = _env_int("OCR_MAX_CHARS_PER_PAGE", 6000)
        with open(pdf_path, "rb") as pdf_file:
            checksum = hashlib.sha256(pdf_file.read()).hexdigest()

        now_utc = datetime.utcnow().isoformat()
        document_id = str(uuid.uuid4())
        document = {
            "id": document_id,
            "document_name": document_name,
            "document_type": document_type,
            "discipline": discipline,
            "revision": revision,
            "issue_date": resolved_issue_date.isoformat(),
            "governing_priority": int(priority),
            "source_path": pdf_path,
            "checksum": checksum,
            "created_at": now_utc,
            "updated_at": now_utc,
        }

        pages: list[dict] = []
        sections: list[dict] = []
        content_blocks: list[dict] = []

        for page_number, page in enumerate(pdf, start=1):
            page_type = detect_page_type(page)
            page_id = str(uuid.uuid4())
            pages.append(
                {
                    "id": page_id,
                    "document_id": document_id,
                    "page_number": page_number,
                    "width": page.rect.width,
                    "height": page.rect.height,
                    "page_type": page_type,
                }
            )

            for block in extract_text_blocks(page):
                block_text = _sanitize_text(block["text"])
                section_info = detect_section(block_text, block["font_size"])
                if section_info:
                    sections.append(
                        {
                            "id": str(uuid.uuid4()),
                            "document_id": document_id,
                            "section_code": section_info["section_code"],
                            "section_title": section_info["section_title"],
                            "parent_section_id": None,
                            "section_type": "SECTION",
                        }
                    )

                content_blocks.append(
                    {
                        "id": str(uuid.uuid4()),
                        "page_id": page_id,
                        "block_type": "PARAGRAPH",
                        "text": block_text,
                        "bbox": block["bbox"],
                        "font_size": block["font_size"],
                        "confidence": block["confidence"],
                    }
                )

            for table_text in extract_tables(pdf_path, page_number):
                content_blocks.append(
                    {
                        "id": str(uuid.uuid4()),
                        "page_id": page_id,
                        "block_type": "TABLE",
                        "text": _sanitize_text(table_text),
                        "bbox": {},
                        "font_size": 0.0,
                        "confidence": 0.95,
                    }
                )

            for img in extract_images(page):
                content_blocks.append(
                    {
                        "id": str(uuid.uuid4()),
                        "page_id": page_id,
                        "block_type": "IMAGE",
                        "text": _sanitize_text(str(img["meta"])),
                        "bbox": {},
                        "font_size": 0.0,
                        "confidence": 1.0,
                    }
                )

            if enable_image_ocr:
                ocr_result = extract_page_ocr_text(
                    page,
                    dpi=ocr_dpi,
                    min_confidence=ocr_min_confidence,
                    max_chars=ocr_max_chars,
                )
                if ocr_result and ocr_result.get("text"):
                    content_blocks.append(
                        {
                            "id": str(uuid.uuid4()),
                            "page_id": page_id,
                            "block_type": "OCR_TEXT",
                            "text": _sanitize_text(ocr_result["text"]),
                            "bbox": ocr_result.get("bbox", {}),
                            "font_size": 0.0,
                            "confidence": float(ocr_result.get("confidence", 0.0)),
                        }
                    )

        write_ingestion_artifacts(
            document=document,
            pages=pages,
            sections=sections,
            content_blocks=content_blocks,
            source_pdf_path=pdf_path,
        )
        return document_id
    except Exception:
        logger.exception(
            "ingest_pdf(file-based): failed | path=%s | document_name=%s | document_type=%s",
            pdf_path,
            document_name,
            document_type,
        )
        raise
    finally:
        if pdf is not None:
            pdf.close()


# if __name__ == "__main__":
    # ingest_pdf(
    #     pdf_path="Specification 26 05 36.pdf",
    #     document_name="Cable Tray Specification",
    #     document_type="SPECIFICATION",
    #     discipline="ELECTRICAL",
    #     priority=1
    # )

    # ingest_pdf(
    #     pdf_path="05 43 00 - LAB - RD-03b - Cable Tray Support Detail.pdf",
    #     document_name="Cable Tray Support Drawing",
    #     document_type="DRAWING",
    #     discipline="ELECTRICAL",
    #     priority=3
    # )
