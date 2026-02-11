from sqlalchemy import Text, ForeignKey, String, Integer
from sqlalchemy.orm import Mapped, mapped_column
from app.core.database import Base
import uuid

class SemanticChunk(Base):
    __tablename__ = "semantic_chunks"

    id: Mapped[uuid.UUID] = mapped_column(primary_key=True, default=uuid.uuid4)

    document_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("documents.id"))
    section_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("sections.id"))
    page_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("pages.id"))

    chunk_type: Mapped[str] = mapped_column(String(50))
    discipline: Mapped[str] = mapped_column(String(50))
    intent: Mapped[str] = mapped_column(String(100))

    content: Mapped[str] = mapped_column(Text)
    normalized_content: Mapped[str] = mapped_column(Text)

    authority_level: Mapped[int] = mapped_column(Integer)
