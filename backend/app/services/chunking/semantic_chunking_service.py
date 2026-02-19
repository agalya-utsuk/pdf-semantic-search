import re
import uuid
import os

from app.core.database import DBSession
from app.models.content_block import ContentBlock
from app.models.document import Document
from app.models.embedding import ChunkEmbedding
from app.models.numeric_entity import NumericEntity
from app.models.page import Page
from app.models.section import Section
from app.models.semantic_chunk import SemanticChunk
from app.services.chunking.numeric_extractor import extract_numeric_entities
from app.services.chunking.rule_engine import detect_chunk_type
from app.services.pdf_ingestion.section_detector import detect_section
from app.services.storage.file_index_store import (
    is_file_based_mode_enabled,
    load_latest_ingestion_artifacts,
    write_chunk_artifacts,
)

MAX_CHUNK_LENGTH = 900
MIN_CHUNK_LENGTH = 300
CHUNK_OVERLAP_CHARS = 140


def _sanitize_text(value: str) -> str:
    return value.replace("\x00", "")


def _normalize_whitespace(value: str) -> str:
    return re.sub(r"\s+", " ", value).strip()


def _env_flag(name: str, default: bool = False) -> bool:
    value = os.getenv(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


def _bbox_sort_key(bbox) -> tuple[float, float]:
    # bbox may be [x0, y0, x1, y1] or {"x0":..., "y0":...}
    if isinstance(bbox, (list, tuple)) and len(bbox) >= 2:
        return (float(bbox[1]), float(bbox[0]))
    if isinstance(bbox, dict):
        y = bbox.get("y0", bbox.get("top", 0.0))
        x = bbox.get("x0", bbox.get("left", 0.0))
        return (float(y), float(x))
    return (0.0, 0.0)


def _split_long_text(text: str, max_length: int = MAX_CHUNK_LENGTH) -> list[str]:
    clean_text = _normalize_whitespace(text)
    if len(clean_text) <= max_length:
        return [clean_text]

    sentence_like_parts = re.split(r"(?<=[.!?;:])\s+", clean_text)
    chunks: list[str] = []
    current = ""

    for part in sentence_like_parts:
        if not part:
            continue
        proposed = f"{current} {part}".strip() if current else part
        if len(proposed) <= max_length:
            current = proposed
            continue

        if current:
            chunks.append(current)
            tail = current[-CHUNK_OVERLAP_CHARS:].strip()
            current = f"{tail} {part}".strip() if tail else part
        else:
            # Fallback for very long unpunctuated strings.
            chunks.append(part[:max_length].strip())
            current = part[max_length:].strip()

    if current:
        chunks.append(current)

    return [chunk for chunk in chunks if chunk]


def _ensure_default_section(db, document_id: uuid.UUID) -> Section:
    section = (
        db.query(Section)
        .filter(Section.document_id == document_id)
        .filter(Section.section_code == "0")
        .first()
    )
    if section:
        return section

    section = Section(
        id=uuid.uuid4(),
        document_id=document_id,
        section_code="0",
        section_title="Unsectioned Content",
        section_type="SECTION",
    )
    db.add(section)
    db.flush()
    return section


def _section_key(section_code: str | None) -> tuple[int, ...]:
    if not section_code:
        return (0,)
    parts = [int(part) for part in section_code.split(".") if part.isdigit()]
    return tuple(parts or [0])


def _clear_existing_semantic_data(db, document_id: uuid.UUID) -> None:
    existing_chunk_ids = [
        row[0]
        for row in db.query(SemanticChunk.id)
        .filter(SemanticChunk.document_id == document_id)
        .all()
    ]
    if not existing_chunk_ids:
        return

    db.query(NumericEntity).filter(NumericEntity.chunk_id.in_(existing_chunk_ids)).delete(
        synchronize_session=False
    )
    db.query(ChunkEmbedding).filter(ChunkEmbedding.chunk_id.in_(existing_chunk_ids)).delete(
        synchronize_session=False
    )
    db.query(SemanticChunk).filter(SemanticChunk.id.in_(existing_chunk_ids)).delete(
        synchronize_session=False
    )


def run_semantic_chunking(document_id: uuid.UUID | str):
    if is_file_based_mode_enabled():
        _run_semantic_chunking_file_based(document_id)
        return

    db = DBSession()
    try:
        document = db.query(Document).filter(Document.id == document_id).first()
        if not document:
            raise ValueError(f"Document not found: {document_id}")

        _clear_existing_semantic_data(db, document.id)

        sections = (
            db.query(Section)
            .filter(Section.document_id == document.id)
            .all()
        )
        sections_by_code = {section.section_code: section for section in sections}
        current_section = sections_by_code.get("0") or _ensure_default_section(db, document.id)

        indexed_block_types = ["PARAGRAPH", "TABLE"]
        # Keep existing behavior unless explicitly enabled.
        if _env_flag("ENABLE_OCR_IN_SEARCH", False):
            indexed_block_types.append("OCR_TEXT")

        blocks = (
            db.query(ContentBlock, Page)
            .join(Page, Page.id == ContentBlock.page_id)
            .filter(Page.document_id == document.id)
            .filter(ContentBlock.block_type.in_(indexed_block_types))
            .order_by(Page.page_number)
            .all()
        )
        blocks = sorted(
            blocks,
            key=lambda item: (item[1].page_number, *_bbox_sort_key(item[0].bbox)),
        )

        buffer = ""
        buffer_page_id = None

        for block, page in blocks:
            raw_text = block.text or ""
            normalized_text = _normalize_whitespace(_sanitize_text(raw_text))
            if not normalized_text:
                continue

            section_info = detect_section(normalized_text, block.font_size or 0.0)
            if section_info:
                if len(buffer) >= MIN_CHUNK_LENGTH:
                    _persist_chunk(
                        db=db,
                        document_id=document.id,
                        section_id=current_section.id,
                        page_id=buffer_page_id or page.id,
                        text=buffer,
                        authority_level=document.governing_priority,
                    )
                    buffer = ""

                detected_code = section_info["section_code"]
                if detected_code not in sections_by_code:
                    new_section = Section(
                        id=uuid.uuid4(),
                        document_id=document.id,
                        section_code=detected_code,
                        section_title=section_info["section_title"],
                        section_type="SECTION",
                    )
                    db.add(new_section)
                    db.flush()
                    sections_by_code[detected_code] = new_section
                current_section = sections_by_code[detected_code]
                continue

            if not buffer:
                buffer_page_id = page.id
                buffer = normalized_text
            else:
                candidate = f"{buffer} {normalized_text}"
                if len(candidate) > MAX_CHUNK_LENGTH:
                    _persist_chunk(
                        db=db,
                        document_id=document.id,
                        section_id=current_section.id,
                        page_id=buffer_page_id or page.id,
                        text=buffer,
                        authority_level=document.governing_priority,
                    )
                    tail = buffer[-CHUNK_OVERLAP_CHARS:].strip()
                    buffer = f"{tail} {normalized_text}".strip() if tail else normalized_text
                    buffer_page_id = page.id
                else:
                    buffer = candidate

            if len(buffer) >= MAX_CHUNK_LENGTH:
                _persist_chunk(
                    db=db,
                    document_id=document.id,
                    section_id=current_section.id,
                    page_id=buffer_page_id or page.id,
                    text=buffer,
                    authority_level=document.governing_priority,
                )
                buffer = ""
                buffer_page_id = None

        if buffer.strip():
            _persist_chunk(
                db=db,
                document_id=document.id,
                section_id=current_section.id,
                page_id=buffer_page_id,
                text=buffer,
                authority_level=document.governing_priority,
            )

        db.commit()
    finally:
        db.close()


def _run_semantic_chunking_file_based(document_id: uuid.UUID | str) -> None:
    ingestion_payload = load_latest_ingestion_artifacts(str(document_id))
    if not ingestion_payload:
        raise ValueError(f"Document not found in file-based ingestion artifacts: {document_id}")

    document = ingestion_payload.get("document") or {}
    pages = ingestion_payload.get("pages") or []
    sections = ingestion_payload.get("sections") or []
    content_blocks = ingestion_payload.get("content_blocks") or []
    if str(document.get("id", "")).strip() != str(document_id).strip():
        raise ValueError(f"Document mismatch for file-based chunking: {document_id}")

    sections_by_code: dict[str, dict] = {}
    for section in sections:
        section_code = str(section.get("section_code") or "").strip()
        if section_code:
            sections_by_code[section_code] = section

    current_section = sections_by_code.get("0")
    if not current_section:
        current_section = {
            "id": str(uuid.uuid4()),
            "document_id": str(document.get("id")),
            "section_code": "0",
            "section_title": "Unsectioned Content",
            "section_type": "SECTION",
            "parent_section_id": None,
        }
        sections_by_code["0"] = current_section

    indexed_block_types = ["PARAGRAPH", "TABLE"]
    if _env_flag("ENABLE_OCR_IN_SEARCH", False):
        indexed_block_types.append("OCR_TEXT")

    pages_by_id = {str(page.get("id")): page for page in pages}
    blocks: list[tuple[dict, dict]] = []
    for block in content_blocks:
        if str(block.get("block_type", "")).upper() not in indexed_block_types:
            continue
        page = pages_by_id.get(str(block.get("page_id")))
        if not page:
            continue
        blocks.append((block, page))
    blocks = sorted(
        blocks,
        key=lambda item: (int(item[1].get("page_number") or 0), *_bbox_sort_key(item[0].get("bbox"))),
    )

    chunks: list[dict] = []
    numeric_entities: list[dict] = []
    buffer = ""
    buffer_page_id = None
    authority_level = int(document.get("governing_priority") or 0)
    discipline = str(document.get("discipline") or "ELECTRICAL")

    def persist_chunk(section_id: str, page_id: str | None, text: str) -> None:
        for split_text in _split_long_text(text):
            clean_text = _sanitize_text(split_text)
            normalized_content = _normalize_whitespace(clean_text).lower()
            if not normalized_content:
                continue
            chunk_id = str(uuid.uuid4())
            chunk_type = detect_chunk_type(clean_text)
            chunks.append(
                {
                    "id": chunk_id,
                    "document_id": str(document.get("id")),
                    "section_id": section_id,
                    "page_id": page_id,
                    "chunk_type": chunk_type,
                    "discipline": discipline,
                    "intent": chunk_type.lower(),
                    "content": clean_text,
                    "normalized_content": normalized_content,
                    "authority_level": authority_level,
                }
            )
            for entity in extract_numeric_entities(clean_text):
                numeric_entities.append(
                    {
                        "id": str(uuid.uuid4()),
                        "chunk_id": chunk_id,
                        "entity_name": "numeric_value",
                        "value": entity["value"],
                        "unit": entity["unit"] or "",
                        "comparator": "=",
                        "context": _sanitize_text(entity["context"]),
                    }
                )

    for block, page in blocks:
        raw_text = block.get("text") or ""
        normalized_text = _normalize_whitespace(_sanitize_text(raw_text))
        if not normalized_text:
            continue

        section_info = detect_section(normalized_text, float(block.get("font_size") or 0.0))
        if section_info:
            if len(buffer) >= MIN_CHUNK_LENGTH:
                persist_chunk(
                    section_id=str(current_section["id"]),
                    page_id=buffer_page_id or str(page.get("id")),
                    text=buffer,
                )
                buffer = ""

            detected_code = section_info["section_code"]
            if detected_code not in sections_by_code:
                sections_by_code[detected_code] = {
                    "id": str(uuid.uuid4()),
                    "document_id": str(document.get("id")),
                    "section_code": detected_code,
                    "section_title": section_info["section_title"],
                    "section_type": "SECTION",
                    "parent_section_id": None,
                }
            current_section = sections_by_code[detected_code]
            continue

        if not buffer:
            buffer_page_id = str(page.get("id"))
            buffer = normalized_text
        else:
            candidate = f"{buffer} {normalized_text}"
            if len(candidate) > MAX_CHUNK_LENGTH:
                persist_chunk(
                    section_id=str(current_section["id"]),
                    page_id=buffer_page_id or str(page.get("id")),
                    text=buffer,
                )
                tail = buffer[-CHUNK_OVERLAP_CHARS:].strip()
                buffer = f"{tail} {normalized_text}".strip() if tail else normalized_text
                buffer_page_id = str(page.get("id"))
            else:
                buffer = candidate

        if len(buffer) >= MAX_CHUNK_LENGTH:
            persist_chunk(
                section_id=str(current_section["id"]),
                page_id=buffer_page_id or str(page.get("id")),
                text=buffer,
            )
            buffer = ""
            buffer_page_id = None

    if buffer.strip():
        persist_chunk(
            section_id=str(current_section["id"]),
            page_id=buffer_page_id,
            text=buffer,
        )

    write_chunk_artifacts(
        run_id=str(ingestion_payload.get("run_id")),
        document=document,
        pages=pages,
        sections=list(sections_by_code.values()),
        chunks=chunks,
        numeric_entities=numeric_entities,
    )


def _persist_chunk(db, document_id, section_id, page_id, text, authority_level: int):
    for split_text in _split_long_text(text):
        clean_text = _sanitize_text(split_text)
        normalized_content = _normalize_whitespace(clean_text).lower()
        if not normalized_content:
            continue

        chunk_type = detect_chunk_type(clean_text)
        chunk = SemanticChunk(
            id=uuid.uuid4(),
            document_id=document_id,
            section_id=section_id,
            page_id=page_id,
            chunk_type=chunk_type,
            discipline="ELECTRICAL",
            intent=chunk_type.lower(),
            content=clean_text,
            normalized_content=normalized_content,
            authority_level=authority_level,
        )

        db.add(chunk)
        db.flush()

        for entity in extract_numeric_entities(clean_text):
            db.add(
                NumericEntity(
                    id=uuid.uuid4(),
                    chunk_id=chunk.id,
                    entity_name="numeric_value",
                    value=entity["value"],
                    unit=entity["unit"] or "",
                    comparator="=",
                    context=_sanitize_text(entity["context"]),
                )
            )
