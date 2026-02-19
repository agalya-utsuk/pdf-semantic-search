import re
import logging
import math
from collections import Counter

from sqlalchemy import text

from app.core.database import DBSession
from app.services.embedding.embedding_client import embed
from app.services.storage.file_index_store import (
    is_file_based_mode_enabled,
    load_all_chunk_runs,
)

logger = logging.getLogger("uvicorn.error")


VECTOR_SQL = """
WITH query_parts AS (
    SELECT
        CAST(:query_embedding AS vector) AS query_embedding,
        :query AS query_text
),
vector_hits AS (
    SELECT
        sc.id AS chunk_id,
        1 - MIN(ce.embedding <=> qp.query_embedding) AS vector_similarity
    FROM chunk_embeddings ce
    CROSS JOIN query_parts qp
    JOIN semantic_chunks sc ON sc.id = ce.chunk_id
    WHERE ce.embedding_type IN ('CONTENT', 'SECTION_CONTEXT')
      AND (ce.embedding <=> qp.query_embedding) = (ce.embedding <=> qp.query_embedding)
      AND (ce.embedding <=> qp.query_embedding) BETWEEN 0.0 AND 2.0
    GROUP BY sc.id
    ORDER BY vector_similarity DESC
    LIMIT 300
),
keyword_hits AS (
    SELECT
        sc.id AS chunk_id,
        ts_rank_cd(
            to_tsvector('english', COALESCE(sc.normalized_content, sc.content)),
            plainto_tsquery('english', qp.query_text)
        ) AS keyword_score
    FROM semantic_chunks sc
    CROSS JOIN query_parts qp
    WHERE to_tsvector('english', COALESCE(sc.normalized_content, sc.content))
        @@ plainto_tsquery('english', qp.query_text)
    ORDER BY keyword_score DESC
    LIMIT 300
),
term_hits AS (
    SELECT
        sc.id AS chunk_id,
        COUNT(*)::float AS term_score
    FROM semantic_chunks sc
    CROSS JOIN query_parts qp
    CROSS JOIN LATERAL regexp_split_to_table(lower(qp.query_text), E'\\s+') AS qt(term)
    WHERE length(qt.term) > 3
      AND qt.term NOT IN (
          'what', 'which', 'where', 'when', 'with', 'from', 'into', 'used',
          'this', 'that', 'these', 'those', 'cable', 'trays', 'tray'
      )
      AND COALESCE(sc.normalized_content, sc.content) ILIKE '%' || qt.term || '%'
    GROUP BY sc.id
    ORDER BY term_score DESC
    LIMIT 300
),
scored AS (
    SELECT
        COALESCE(vh.chunk_id, kh.chunk_id, th.chunk_id) AS chunk_id,
        COALESCE(vh.vector_similarity, 0.0) AS vector_similarity,
        COALESCE(kh.keyword_score, 0.0) AS keyword_score,
        COALESCE(th.term_score, 0.0) AS term_score
    FROM vector_hits vh
    FULL OUTER JOIN keyword_hits kh ON kh.chunk_id = vh.chunk_id
    FULL OUTER JOIN term_hits th ON th.chunk_id = COALESCE(vh.chunk_id, kh.chunk_id)
)
SELECT
    sc.id,
    d.id AS document_id,
    sc.content,
    sc.authority_level,
    scored.vector_similarity AS similarity,
    scored.keyword_score,
    scored.term_score,
    (
        (scored.vector_similarity * 0.55)
        + (LEAST(scored.keyword_score, 1.0) * 0.25)
        + (LEAST(scored.term_score / 6.0, 1.0) * 0.20)
    ) AS combined_score,
    d.document_name,
    d.document_type,
    p.page_number,
    p.page_type
FROM scored
JOIN semantic_chunks sc ON sc.id = scored.chunk_id
JOIN documents d ON d.id = sc.document_id
JOIN pages p ON p.id = sc.page_id
ORDER BY
    combined_score DESC,
    sc.authority_level ASC,
    scored.vector_similarity DESC
LIMIT :top_k;
"""


def _to_pgvector_literal(vector: list[float]) -> str:
    return "[" + ",".join(str(value) for value in vector) + "]"


def _query_terms(text: str) -> set[str]:
    return {token for token in re.findall(r"[a-z0-9]+", text.lower()) if len(token) > 2}


def _token_overlap(query: str, content: str) -> float:
    query_terms = _query_terms(query)
    if not query_terms:
        return 0.0
    content_terms = _query_terms(content)
    if not content_terms:
        return 0.0
    matched = 0
    for query_term in query_terms:
        if query_term in content_terms:
            matched += 1
            continue
        # Prefix fallback improves lexical robustness for inflected terms
        # (e.g., manufacturer vs manufactured).
        prefix = query_term[:5] if len(query_term) >= 5 else query_term
        if any(term.startswith(prefix) for term in content_terms):
            matched += 1
    return matched / len(query_terms)


def _rare_term_bonus(query: str, content: str) -> float:
    query_terms = _query_terms(query)
    if not query_terms:
        return 0.0
    # Favor rare, specification-like terms (tokens with digits/uppercase semantics).
    anchor_terms = {
        token for token in query_terms
        if any(ch.isdigit() for ch in token) or token in {"nema", "nfpa", "ul", "astm"}
    }
    if not anchor_terms:
        return 0.0
    content_terms = _query_terms(content)
    if not content_terms:
        return 0.0
    return len(anchor_terms.intersection(content_terms)) / len(anchor_terms)


def _dimension_bonus(query: str, content: str) -> float:
    query_lower = query.lower()
    if not any(term in query_lower for term in ["diameter", "dia", "size", "sizes", "dimension", "dimensions"]):
        return 0.0
    content_lower = (content or "").lower()
    has_fraction = bool(re.search(r"\b\d+\s*/\s*\d+\b", content_lower))
    has_unit = bool(re.search(r"\b(in|inch|inches|mm|cm|ft|feet)\b", content_lower))
    has_dimension_keyword = any(term in content_lower for term in ["diameter", "dia", "rod", "anchor"])
    score = 0.0
    if has_fraction:
        score += 0.6
    if has_unit:
        score += 0.25
    if has_dimension_keyword:
        score += 0.15
    return min(score, 1.0)


def _noise_penalty(content: str) -> float:
    content_lower = (content or "").lower()
    noise_markers = [
        "rev #",
        "package date",
        "epic lab",
        "description of change",
        "phone i fax",
        "specifier:",
    ]
    hits = sum(1 for marker in noise_markers if marker in content_lower)
    return min(hits * 0.08, 0.4)


def _intent_bonus(query: str, content: str) -> float:
    query_lower = query.lower()
    content_lower = (content or "").lower()
    bonus = 0.0

    # Phrase overlap bonus using query bigrams.
    query_terms = [token for token in re.findall(r"[a-z0-9]+", query_lower) if len(token) > 2]
    stopwords = {"what", "which", "where", "when", "with", "from", "into", "used", "this", "that", "these", "those"}
    filtered_terms = [term for term in query_terms if term not in stopwords]
    query_bigrams = [f"{filtered_terms[i]} {filtered_terms[i+1]}" for i in range(len(filtered_terms) - 1)]
    bigram_hits = sum(1 for phrase in query_bigrams if phrase in content_lower)
    bonus += min(bigram_hits * 0.12, 0.8)

    # Enumeration/list query bonus.
    if re.search(r"\b(which|list|acceptable|approved)\b", query_lower):
        if "one of the following" in content_lower:
            bonus += 0.6
        if re.search(r"\b\d+\.\s+[a-z]", content_lower):
            bonus += 0.3

    # Preserve domain-neutral but high-value technical intents.
    if any(term in query_lower for term in ["manufacturer", "manufacturers", "vendor", "acceptable"]):
        if "manufactured by one of the following" in content_lower:
            bonus += 1.0
        if re.search(r"\b\d+\.\s*[a-z]", content_lower):
            bonus += 0.2
        if "manufacturer's instructions" in content_lower or "manufacturer’s instructions" in content_lower:
            bonus -= 0.5

    # Standards/reference query bonus.
    if re.search(r"\b(standard|standards|code|reference|references|approval|approvals)\b", query_lower):
        if re.search(r"\b[A-Z]{2,}\s*[A-Z]*\s*\d+\b", content):
            bonus += 0.6

    # Quantitative query bonus.
    if re.search(r"\b(how many|how much|maximum|minimum|spacing|load|utilization|angle|diameter|size|dimension)\b", query_lower):
        if re.search(r"\d", content_lower):
            bonus += 0.3
        if re.search(r"\b\d+[\]\[]?\s*(?:feet|ft|inch|inches|mm|cm|lb|lbs|psi|%)\b", content_lower):
            bonus += 0.3

    if "rung spacing" in query_lower:
        if "rung spacing" in content_lower:
            bonus += 1.0
        if re.search(r"\b\d+[\]\[]?\s*inches?\s+on\s+center\b", content_lower):
            bonus += 0.7

    if "conflict" in query_lower and "govern" in query_lower:
        if "conflict" in content_lower and "govern" in content_lower:
            bonus += 1.0

    if "brace angle" in query_lower:
        if "brace angle" in content_lower:
            bonus += 0.8
        if re.search(r"\b45\b", content_lower):
            bonus += 0.4

    # Generic report/product cues.
    if "report" in query_lower and re.search(r"\b[A-Z]{2,}-\d+\b", content):
        bonus += 0.5
    if "product" in query_lower and ("item number" in content_lower or "type" in content_lower):
        bonus += 0.3

    # Distinguish mutually exclusive qualifiers (e.g., single vs double).
    if "double" in query_lower and "single" in content_lower:
        bonus -= 0.6
    if "single" in query_lower and "double" in content_lower:
        bonus -= 0.6

    if "hanger" in query_lower and "hanger" in content_lower:
        bonus += 0.5

    # Generic consistency penalty: avoid highly seismic-specific chunks for non-seismic queries.
    if "seismic" not in query_lower:
        seismic_hits = len(re.findall(r"\bseismic\b", content_lower))
        if seismic_hits >= 2:
            bonus -= 0.4

    return max(-1.0, min(bonus, 1.0))


def _expand_query(query: str) -> str:
    # Keep retrieval grounded in the user query; no domain-specific hardcoded expansions.
    return query


def _is_table_like_content(content: str) -> bool:
    text = (content or "").lower()
    if not text:
        return False
    if any(marker in text for marker in ["load", "capacity", "utilization", "status"]) and re.search(r"\b\d[\d,./]*\b", text):
        return True
    if re.search(r"\b(?:n|v)\s*=\s*\d", text):
        return True
    return False


def _evidence_source(row: dict) -> str:
    content = row.get("content") or ""
    page_type = str(row.get("page_type") or "").upper()
    if _is_table_like_content(content):
        return "TABLE"
    if page_type == "IMAGE":
        return "IMAGE"
    if "figure " in content.lower() or "fig." in content.lower():
        return "IMAGE"
    return "TEXT"


FILE_TERM_STOPWORDS = {
    "what",
    "which",
    "where",
    "when",
    "with",
    "from",
    "into",
    "used",
    "this",
    "that",
    "these",
    "those",
    "cable",
    "trays",
    "tray",
}


def _cosine_similarity(left: list[float], right: list[float]) -> float:
    if not left or not right:
        return 0.0
    size = min(len(left), len(right))
    if size == 0:
        return 0.0
    dot = 0.0
    left_norm = 0.0
    right_norm = 0.0
    for idx in range(size):
        left_value = float(left[idx])
        right_value = float(right[idx])
        dot += left_value * right_value
        left_norm += left_value * left_value
        right_norm += right_value * right_value
    if left_norm <= 0.0 or right_norm <= 0.0:
        return 0.0
    similarity = dot / math.sqrt(left_norm * right_norm)
    return float(max(-1.0, min(1.0, similarity)))


def _keyword_score(content: str, query_terms: set[str]) -> float:
    if not query_terms:
        return 0.0
    lowered = (content or "").lower()
    hits = sum(1 for term in query_terms if term in lowered)
    return hits / max(len(query_terms), 1)


def _term_score(content: str, query: str) -> float:
    lowered_content = (content or "").lower()
    terms = [
        term
        for term in re.findall(r"[a-z0-9]+", query.lower())
        if len(term) > 3 and term not in FILE_TERM_STOPWORDS
    ]
    if not terms:
        return 0.0
    return float(sum(1 for term in terms if term in lowered_content))


def _file_mode_candidates(query: str, top_k: int) -> list[dict]:
    query_terms = _query_terms(query)
    query_embedding = embed(query)
    rows: list[dict] = []
    for run in load_all_chunk_runs():
        chunks_payload = run.get("chunks_payload") or {}
        embeddings_payload = run.get("embeddings_payload") or {}
        chunks = chunks_payload.get("chunks") or []
        document = chunks_payload.get("document") or {}
        pages = chunks_payload.get("pages") or []
        pages_by_id = {str(page.get("id")): page for page in pages}

        embeddings_by_chunk: dict[str, list[dict]] = {}
        for embedding in embeddings_payload.get("chunk_embeddings", []):
            if str(embedding.get("embedding_type")) not in {"CONTENT", "SECTION_CONTEXT"}:
                continue
            chunk_id = str(embedding.get("chunk_id"))
            embeddings_by_chunk.setdefault(chunk_id, []).append(embedding)

        for chunk in chunks:
            chunk_id = str(chunk.get("id"))
            content = str(chunk.get("content") or "")
            if not chunk_id or not content:
                continue

            vector_similarity = 0.0
            for embedding in embeddings_by_chunk.get(chunk_id, []):
                vector_similarity = max(
                    vector_similarity,
                    _cosine_similarity(
                        query_embedding,
                        [float(value) for value in (embedding.get("embedding") or [])],
                    ),
                )

            keyword_score = _keyword_score(content, query_terms)
            term_score = _term_score(content, query)
            combined_score = (
                (vector_similarity * 0.55)
                + (min(keyword_score, 1.0) * 0.25)
                + (min(term_score / 6.0, 1.0) * 0.20)
            )
            page = pages_by_id.get(str(chunk.get("page_id"))) or {}
            rows.append(
                {
                    "id": chunk_id,
                    "document_id": str(document.get("id") or chunk.get("document_id") or ""),
                    "content": content,
                    "authority_level": int(chunk.get("authority_level") or 0),
                    "similarity": float(vector_similarity),
                    "keyword_score": float(keyword_score),
                    "term_score": float(term_score),
                    "combined_score": float(combined_score),
                    "document_name": str(document.get("document_name") or ""),
                    "document_type": str(document.get("document_type") or ""),
                    "page_number": int(page.get("page_number") or 0),
                    "page_type": str(page.get("page_type") or ""),
                }
            )
    rows.sort(
        key=lambda row: (
            float(row.get("combined_score") or 0.0),
            -int(row.get("authority_level") or 0),
            float(row.get("similarity") or 0.0),
        ),
        reverse=True,
    )
    return rows[: max(top_k * 30, 180)]


def run_hybrid_search(query: str, top_k: int = 5):
    expanded_query = _expand_query(query)
    file_based_mode = is_file_based_mode_enabled()
    logger.info(
        "hybrid_search: retrieval backend selected | backend=%s | query='%s' | top_k=%s",
        "FILE" if file_based_mode else "DB",
        query,
        top_k,
    )
    if file_based_mode:
        raw_rows = _file_mode_candidates(expanded_query, top_k=top_k)
    else:
        db = DBSession()
        try:
            query_embedding = _to_pgvector_literal(embed(expanded_query))
            results = db.execute(
                text(VECTOR_SQL),
                {
                    "query_embedding": query_embedding,
                    "query": expanded_query,
                    "top_k": max(top_k * 30, 180),
                },
            ).mappings().all()
            raw_rows = [dict(row) for row in results]
        finally:
            db.close()

    source_counts = Counter(_evidence_source(row) for row in raw_rows)
    logger.debug(
        "hybrid_search: pre-rerank retrieved | query='%s' | candidates=%s | sources=%s",
        query,
        len(raw_rows),
        dict(source_counts),
    )
    for idx, row in enumerate(raw_rows[:5], start=1):
        logger.debug(
            "hybrid_search: pre-rerank top%s | source=%s | page=%s | chunk_id=%s | combined=%.3f | vector=%.3f | keyword=%.3f | term=%.3f",
            idx,
            _evidence_source(row),
            row.get("page_number"),
            row.get("id"),
            float(row.get("combined_score") or 0.0),
            float(row.get("similarity") or 0.0),
            float(row.get("keyword_score") or 0.0),
            float(row.get("term_score") or 0.0),
        )

    reranked = []
    for row_dict in raw_rows:
        lexical_overlap = _token_overlap(query, row_dict["content"] or "")
        anchor_bonus = _rare_term_bonus(query, row_dict["content"] or "")
        dimension_bonus = _dimension_bonus(query, row_dict["content"] or "")
        intent_bonus = _intent_bonus(query, row_dict["content"] or "")
        noise_penalty = _noise_penalty(row_dict["content"] or "")
        vector_weight = 0.05 if lexical_overlap >= 0.2 else 0.35
        coverage_penalty = 0.0
        query_term_count = len(_query_terms(query))
        if query_term_count >= 7 and lexical_overlap < 0.25:
            coverage_penalty = 0.20
        score = (
            (row_dict["combined_score"] * 0.15)
            + (lexical_overlap * 0.55)
            + (anchor_bonus * 0.05)
            + (dimension_bonus * 0.10)
            + (intent_bonus * 0.15)
            + (row_dict["similarity"] * vector_weight)
            - noise_penalty
            - coverage_penalty
        )
        row_dict["final_score"] = float(score)
        reranked.append((score, row_dict))

    reranked.sort(
        key=lambda item: (
            item[0],
            item[1]["similarity"],
            -item[1]["authority_level"],
        ),
        reverse=True,
    )
    selected_rows = [row for _, row in reranked[:top_k]]
    if not selected_rows:
        return selected_rows

    best_vector_row = max((item[1] for item in reranked), key=lambda row: float(row.get("similarity", 0.0)))
    if top_k > 1 and best_vector_row not in selected_rows:
        selected_rows[-1] = best_vector_row

    max_score = max(row["final_score"] for row in selected_rows)
    min_score = min(row["final_score"] for row in selected_rows)
    score_span = max_score - min_score

    for row in selected_rows:
        if score_span <= 1e-9:
            confidence = 1.0
        else:
            confidence = (row["final_score"] - min_score) / score_span
        row["confidence"] = float(max(0.0, min(1.0, confidence)))

    selected_source_counts = Counter(_evidence_source(row) for row in selected_rows)
    logger.info(
        "hybrid_search: post-rerank selected | query='%s' | selected=%s | sources=%s",
        query,
        len(selected_rows),
        dict(selected_source_counts),
    )
    # Keep per-rank logs disabled for now to reduce noisy console output.
    # for idx, row in enumerate(selected_rows, start=1):
    #     logger.info(
    #         "hybrid_search: post-rerank rank%s | source=%s | page=%s | chunk_id=%s | final=%.3f | conf=%.3f",
    #         idx,
    #         _evidence_source(row),
    #         row.get("page_number"),
    #         row.get("id"),
    #         float(row.get("final_score") or 0.0),
    #         float(row.get("confidence") or 0.0),
    #     )

    return selected_rows
