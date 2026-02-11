from pydantic import BaseModel
from typing import List, Optional


class SearchRequest(BaseModel):
    query: str
    top_k: Optional[int] = 5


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
