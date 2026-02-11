import uuid
from app.core.database import DBSession
from app.models.semantic_chunk import SemanticChunk
from app.models.embedding import ChunkEmbedding
from app.models.section import Section
from app.services.embedding.embedding_client import (
    embed,
    get_active_embedding_model_name,
)


def _upsert_chunk_embedding(
    db,
    *,
    chunk_id,
    embedding_type: str,
    vector: list[float],
    model_name: str,
) -> None:
    existing = (
        db.query(ChunkEmbedding)
        .filter(ChunkEmbedding.chunk_id == chunk_id)
        .filter(ChunkEmbedding.embedding_type == embedding_type)
        .first()
    )
    if existing:
        existing.embedding = vector
        existing.model_name = model_name
        return

    db.add(
        ChunkEmbedding(
            id=uuid.uuid4(),
            chunk_id=chunk_id,
            embedding_type=embedding_type,
            embedding=vector,
            model_name=model_name,
        )
    )


def _build_section_context_text(chunk: SemanticChunk, section: Section | None) -> str:
    if not section:
        return chunk.content
    header = f"Section {section.section_code} {section.section_title}".strip()
    return f"{header}. {chunk.content}".strip()


def generate_chunk_embeddings():
    db = DBSession()
    try:
        active_model_name = get_active_embedding_model_name()
        chunks = db.query(SemanticChunk).all()
        sections_by_id = {section.id: section for section in db.query(Section).all()}

        for chunk in chunks:
            content_text = (chunk.content or "").strip()
            if not content_text:
                continue

            content_vector = embed(content_text)
            _upsert_chunk_embedding(
                db,
                chunk_id=chunk.id,
                embedding_type="CONTENT",
                vector=content_vector,
                model_name=active_model_name,
            )

            section = sections_by_id.get(chunk.section_id)
            section_context_text = _build_section_context_text(chunk, section).strip()
            if not section_context_text:
                continue
            section_context_vector = embed(section_context_text)
            _upsert_chunk_embedding(
                db,
                chunk_id=chunk.id,
                embedding_type="SECTION_CONTEXT",
                vector=section_context_vector,
                model_name=active_model_name,
            )

        db.commit()
    finally:
        db.close()


# if __name__ == "__main__":
#     generate_chunk_embeddings()