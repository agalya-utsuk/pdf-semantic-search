from pydantic import BaseModel, Field
from typing import List, Optional


class SearchRequest(BaseModel):
    query: str = Field(..., min_length=1)
    top_k: Optional[int] = Field(default=5, ge=1, le=100)


class ReferenceScores(BaseModel):
    similarity: float
    vector_similarity: Optional[float] = None
    final_score: Optional[float] = None
    confidence: Optional[float] = None


class SearchReference(BaseModel):
    excerpt: str
    document_name: str
    document_type: str
    page_number: int
    authority_level: int
    chunk_id: Optional[str] = None
    scores: ReferenceScores


class SearchResponse(BaseModel):
    query: str
    answer: str
    references: List[SearchReference]
