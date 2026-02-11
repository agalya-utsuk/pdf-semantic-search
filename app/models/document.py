from datetime import date
from sqlalchemy import String, Date, Integer, Text
from sqlalchemy.orm import Mapped, mapped_column
from app.core.database import Base
import uuid

class Document(Base):
    __tablename__ = "documents"

    id: Mapped[uuid.UUID] = mapped_column(primary_key=True, default=uuid.uuid4)

    document_name: Mapped[str] = mapped_column(String, nullable=False)
    document_type: Mapped[str] = mapped_column(String(50))
    discipline: Mapped[str] = mapped_column(String(50))

    revision: Mapped[str] = mapped_column(String(20))
    issue_date: Mapped[date] = mapped_column(Date)

    governing_priority: Mapped[int] = mapped_column(Integer)

    source_path: Mapped[str] = mapped_column(Text)
    checksum: Mapped[str] = mapped_column(String(64))

    created_at: Mapped[str]
    updated_at: Mapped[str]
