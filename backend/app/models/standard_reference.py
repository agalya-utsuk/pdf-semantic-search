from sqlalchemy import ForeignKey, String
from sqlalchemy.orm import Mapped, mapped_column
from app.core.database import Base
import uuid

class StandardReference(Base):
    __tablename__ = "standards_references"

    id: Mapped[uuid.UUID] = mapped_column(primary_key=True, default=uuid.uuid4)
    chunk_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("semantic_chunks.id"))

    standard_name: Mapped[str] = mapped_column(String)
    section: Mapped[str] = mapped_column(String)
    jurisdiction: Mapped[str] = mapped_column(String)
