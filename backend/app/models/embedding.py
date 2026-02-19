from sqlalchemy import ForeignKey, String
from sqlalchemy.orm import Mapped, mapped_column
from pgvector.sqlalchemy import Vector
from app.core.database import Base
import uuid

class ChunkEmbedding(Base):
    __tablename__ = "chunk_embeddings"

    id: Mapped[uuid.UUID] = mapped_column(primary_key=True, default=uuid.uuid4)
    chunk_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("semantic_chunks.id"))

    embedding_type: Mapped[str] = mapped_column(String(50))
    embedding: Mapped[list] = mapped_column(Vector(1536))
    model_name: Mapped[str] = mapped_column(String)
