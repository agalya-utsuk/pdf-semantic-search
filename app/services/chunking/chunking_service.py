from app.core.database import DBSession
from app.models.semantic_chunk import SemanticChunk
from app.models.numeric_entity import NumericEntity
from app.models.content_block import ContentBlock
from app.models.section import Section
from .rule_engine import detect_chunk_type
from .chunk_builder import build_chunks
from .numeric_extractor import extract_numeric_entities
import uuid

def run_semantic_chunking(document_id):
    db = DBSession()

    sections = db.query(Section).filter(
        Section.document_id == document_id
    ).all()

    for section in sections:
        blocks = (
            db.query(ContentBlock)
            .join(ContentBlock.page)
            .filter(ContentBlock.text.isnot(None))
            .all()
        )

        texts = [b.text for b in blocks]
        chunk_texts = build_chunks(texts)

        for text in chunk_texts:
            chunk_type = detect_chunk_type(text)

            chunk = SemanticChunk(
                id=uuid.uuid4(),
                document_id=document_id,
                section_id=section.id,
                page_id=blocks[0].page_id,
                chunk_type=chunk_type,
                discipline="ELECTRICAL",
                intent=chunk_type.lower(),
                content=text,
                normalized_content=text.lower(),
                authority_level=1
            )

            db.add(chunk)
            db.flush()

            for num in extract_numeric_entities(text):
                db.add(NumericEntity(
                    id=uuid.uuid4(),
                    chunk_id=chunk.id,
                    entity_name="value",
                    value=num["value"],
                    unit=num["unit"],
                    comparator="=",
                    context=num["context"]
                ))

        db.commit()

    db.close()
