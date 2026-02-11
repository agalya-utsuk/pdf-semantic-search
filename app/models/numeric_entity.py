from sqlalchemy import ForeignKey, String, Float
from sqlalchemy.orm import Mapped, mapped_column
from app.core.database import Base
import uuid

class NumericEntity(Base):
    __tablename__ = "numeric_entities"

    id: Mapped[uuid.UUID] = mapped_column(primary_key=True, default=uuid.uuid4)
    chunk_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("semantic_chunks.id"))

    entity_name: Mapped[str] = mapped_column(String)
    value: Mapped[float] = mapped_column(Float)
    unit: Mapped[str] = mapped_column(String(20))
    comparator: Mapped[str] = mapped_column(String(10))
    context: Mapped[str] = mapped_column(String)
