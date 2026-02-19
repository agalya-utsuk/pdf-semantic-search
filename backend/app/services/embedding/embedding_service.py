import uuid
from app.core.database import DBSession
from app.models.semantic_chunk import SemanticChunk
from app.models.embedding import ChunkEmbedding
from app.models.section import Section
from app.services.embedding.embedding_client import (
    embed,
    get_active_embedding_model_name,
)
from app.services.storage.file_index_store import (
    is_file_based_mode_enabled,
    load_all_chunk_runs,
    write_embedding_artifacts,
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
    if is_file_based_mode_enabled():
        _generate_chunk_embeddings_file_based()
        return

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


def _generate_chunk_embeddings_file_based() -> None:
    active_model_name = get_active_embedding_model_name()
    for run in load_all_chunk_runs():
        run_id = str(run.get("run_id"))
        chunks_payload = run.get("chunks_payload") or {}
        chunks = chunks_payload.get("chunks") or []
        sections = chunks_payload.get("sections") or []
        sections_by_id = {str(section.get("id")): section for section in sections}

        embeddings_by_key: dict[tuple[str, str], dict] = {}
        for existing in (run.get("embeddings_payload") or {}).get("chunk_embeddings", []):
            key = (str(existing.get("chunk_id")), str(existing.get("embedding_type")))
            embeddings_by_key[key] = existing

        for chunk in chunks:
            chunk_id = str(chunk.get("id"))
            content_text = str(chunk.get("content") or "").strip()
            if not chunk_id or not content_text:
                continue

            section = sections_by_id.get(str(chunk.get("section_id")))
            section_code = str((section or {}).get("section_code") or "").strip()
            section_title = str((section or {}).get("section_title") or "").strip()
            if section:
                header = f"Section {section_code} {section_title}".strip()
                section_context_text = f"{header}. {content_text}".strip()
            else:
                section_context_text = content_text

            content_vector = embed(content_text)
            embeddings_by_key[(chunk_id, "CONTENT")] = {
                "id": str(uuid.uuid4()),
                "chunk_id": chunk_id,
                "embedding_type": "CONTENT",
                "embedding": content_vector,
                "model_name": active_model_name,
            }
            section_context_vector = embed(section_context_text)
            embeddings_by_key[(chunk_id, "SECTION_CONTEXT")] = {
                "id": str(uuid.uuid4()),
                "chunk_id": chunk_id,
                "embedding_type": "SECTION_CONTEXT",
                "embedding": section_context_vector,
                "model_name": active_model_name,
            }

        write_embedding_artifacts(
            run_id=run_id,
            chunk_embeddings=list(embeddings_by_key.values()),
            model_name=active_model_name,
        )


# if __name__ == "__main__":
#     generate_chunk_embeddings()