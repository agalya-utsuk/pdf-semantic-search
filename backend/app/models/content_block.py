from sqlalchemy import Text, Float, ForeignKey, String
from sqlalchemy.orm import Mapped, mapped_column
from sqlalchemy.dialects.postgresql import JSONB
from app.core.database import Base
import uuid

class ContentBlock(Base):
    __tablename__ = "content_blocks"

    id: Mapped[uuid.UUID] = mapped_column(primary_key=True, default=uuid.uuid4)
    page_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("pages.id"))

    block_type: Mapped[str] = mapped_column(String(50))
    text: Mapped[str] = mapped_column(Text)

    bbox: Mapped[dict] = mapped_column(JSONB)
    font_size: Mapped[float] = mapped_column(Float)
    confidence: Mapped[float]
