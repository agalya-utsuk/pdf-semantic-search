from sqlalchemy import ForeignKey, String
from sqlalchemy.orm import Mapped, mapped_column
from app.core.database import Base
import uuid

class ChunkRelationship(Base):
    __tablename__ = "relationships"

    id: Mapped[uuid.UUID] = mapped_column(primary_key=True, default=uuid.uuid4)

    source_chunk_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("semantic_chunks.id")
    )
    target_chunk_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("semantic_chunks.id")
    )

    relation_type: Mapped[str] = mapped_column(String(50))
