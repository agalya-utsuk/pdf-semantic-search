from app.core.database import engine, Base
from sqlalchemy import text
from sqlalchemy.exc import SQLAlchemyError
from app.models import (
    document, page, section, content_block,
    semantic_chunk, embedding, numeric_entity,
    standard_reference, relationship
)


def init():
    try:
        with engine.begin() as connection:
            connection.execute(text("CREATE EXTENSION IF NOT EXISTS vector"))
    except SQLAlchemyError as exc:
        message = str(exc).lower()
        if "permission denied" in message or "must be superuser" in message:
            raise SystemExit(
                "Unable to enable pgvector extension automatically due to DB permissions. "
                "Ask your PostgreSQL admin to run: CREATE EXTENSION IF NOT EXISTS vector;"
            ) from exc
        raise

    Base.metadata.create_all(bind=engine)


if __name__ == "__main__":
    init()
