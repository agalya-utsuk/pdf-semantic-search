from fastapi import FastAPI
import logging
import os
from app.api.semantic_search import router as semantic_search_router

logging.basicConfig(
    level=getattr(logging, os.getenv("LOG_LEVEL", "INFO").upper(), logging.INFO),
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)

app = FastAPI(
    title="PDF Semantic Search Engine",
    version="1.0.0"
)

app.include_router(semantic_search_router)
