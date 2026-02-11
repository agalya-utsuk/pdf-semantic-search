from app.core.database import DBSession
from app.models.document import Document
from app.models.page import Page
from app.models.content_block import ContentBlock
from app.models.section import Section

from .pdf_loader import load_pdf, detect_page_type
from .text_extractor import extract_text_blocks
from .table_extractor import extract_tables
from .image_extractor import extract_images
from .section_detector import detect_section

import uuid
import hashlib
from datetime import datetime, date


def _sanitize_text(value: str) -> str:
    return value.replace("\x00", "")


def ingest_pdf(
        pdf_path: str,
        document_name: str,
        document_type: str,
        discipline: str,
        priority: int,
        revision: str = "INITIAL",
        issue_date: date | None = None
):
    db = DBSession()
    pdf = load_pdf(pdf_path)
    resolved_issue_date = issue_date or date.today()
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
    db.commit()

    current_section = None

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
        db.commit()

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
                db.commit()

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

        db.commit()

    db.close()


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
