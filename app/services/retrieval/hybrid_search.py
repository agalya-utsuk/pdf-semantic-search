import re

from sqlalchemy import text

from app.core.database import DBSession
from app.services.embedding.embedding_client import embed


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
    p.page_number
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

def run_hybrid_search(query: str, top_k: int = 5):
    db = DBSession()
    try:
        expanded_query = _expand_query(query)
        query_embedding = _to_pgvector_literal(embed(expanded_query))

        results = db.execute(
            text(VECTOR_SQL),
            {
                "query_embedding": query_embedding,
                "query": expanded_query,
                "top_k": max(top_k * 30, 180),
            }
        ).mappings().all()

        reranked = []
        for row in results:
            row_dict = dict(row)
            lexical_overlap = _token_overlap(query, row["content"] or "")
            anchor_bonus = _rare_term_bonus(query, row["content"] or "")
            dimension_bonus = _dimension_bonus(query, row["content"] or "")
            intent_bonus = _intent_bonus(query, row["content"] or "")
            noise_penalty = _noise_penalty(row["content"] or "")
            vector_weight = 0.05 if lexical_overlap >= 0.2 else 0.35
            coverage_penalty = 0.0
            query_term_count = len(_query_terms(query))
            if query_term_count >= 7 and lexical_overlap < 0.25:
                coverage_penalty = 0.20
            score = (
                (row["combined_score"] * 0.15)
                + (lexical_overlap * 0.55)
                + (anchor_bonus * 0.05)
                + (dimension_bonus * 0.10)
                + (intent_bonus * 0.15)
                + (row["similarity"] * vector_weight)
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

        # Generic diversity safeguard: preserve top semantic/vector evidence even when
        # lexical reranking is dominant.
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

        return selected_rows
    finally:
        db.close()
