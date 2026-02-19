import hashlib
import os
import re
from math import sqrt
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

EMBEDDING_MODEL = "text-embedding-3-small"
EMBEDDING_DIMENSIONS = 1536
LOCAL_EMBEDDING_MODEL = "local-token-hash-v1"


def _ensure_dimensions(vector: list[float]) -> list[float]:
    if len(vector) == EMBEDDING_DIMENSIONS:
        return vector
    if len(vector) > EMBEDDING_DIMENSIONS:
        return vector[:EMBEDDING_DIMENSIONS]
    return vector + [0.0] * (EMBEDDING_DIMENSIONS - len(vector))


def _tokenize(text: str) -> list[str]:
    return re.findall(r"[a-zA-Z0-9]+(?:[./-][a-zA-Z0-9]+)?", text.lower())


def _local_hash_embedding(text: str) -> list[float]:
    vector = [0.0] * EMBEDDING_DIMENSIONS
    tokens = _tokenize(text)
    if not tokens:
        return vector

    for token in tokens:
        digest = hashlib.sha1(token.encode("utf-8")).digest()
        index = int.from_bytes(digest[:4], "big") % EMBEDDING_DIMENSIONS
        sign = 1.0 if digest[4] % 2 == 0 else -1.0
        vector[index] += sign

    norm = sqrt(sum(value * value for value in vector))
    if norm == 0:
        return vector
    return [value / norm for value in vector]


def _get_openai_key() -> str | None:
    return os.getenv("OPENAI_API_KEY") or os.getenv("OPEN_AI_KEY")


def get_active_embedding_model_name() -> str:
    return EMBEDDING_MODEL if _get_openai_key() else LOCAL_EMBEDDING_MODEL


def embed(text: str) -> list[float]:
    if not text or not isinstance(text, str) or not text.strip():
        return [0.0] * EMBEDDING_DIMENSIONS

    openai_key = _get_openai_key()
    if not openai_key:
        # Token-hash fallback preserves lexical similarity when API credentials are unavailable.
        return _ensure_dimensions(_local_hash_embedding(text))

    client = OpenAI(api_key=openai_key)
    response = client.embeddings.create(
        model=EMBEDDING_MODEL,
        input=text
    )
    return _ensure_dimensions(response.data[0].embedding)
