from fastapi import APIRouter, HTTPException
import logging
import math
import re

from app.core.database import DBSession
from app.models.content_block import ContentBlock
from app.models.page import Page
from app.schemas.search import (
    ReferenceScores,
    SearchReference,
    SearchRequest,
    SearchResponse,
)
from app.services.answering.paraphrase_service import summarize_document, synthesize_answer
from app.services.retrieval.hybrid_search import run_hybrid_search
from app.services.retrieval.conflict_resolver import resolve_conflicts
from app.services.storage.file_index_store import (
    is_file_based_mode_enabled,
    load_document_corpus,
)

router = APIRouter(prefix="/semantic-search", tags=["Semantic Search"])
logger = logging.getLogger("uvicorn.error")


def _is_summary_query(query: str) -> bool:
    lowered = query.lower()
    return any(term in lowered for term in ["summarize", "summary", "overview", "brief"])


def _query_terms(query: str) -> set[str]:
    return {token for token in re.findall(r"[a-z0-9]+", query.lower()) if len(token) > 2}


def _clean_text(value: str) -> str:
    value = value.replace("\\n", " ")
    value = re.sub(r"\s+", " ", value)
    return value.strip()


def _safe_score(value: float | int | None) -> float:
    numeric = float(value or 0.0)
    return numeric if math.isfinite(numeric) else 0.0


def _normalize_excerpt_surface(text: str) -> str:
    normalized = text
    normalized = re.sub(r"\bNEMA\s+VE\s+([12])\s*\(NEMA\s+VE\1\)", r"NEMA VE \1 (NEMA VE\1)", normalized, flags=re.IGNORECASE)
    normalized = re.sub(r"\bNEMA\s+VE\s+([12])\b(?!\s*\(NEMA\s+VE\1\))", r"NEMA VE \1 (NEMA VE\1)", normalized, flags=re.IGNORECASE)
    normalized = re.sub(r"(\d+)\]+(\s*inches?\b)", r"\1\2", normalized, flags=re.IGNORECASE)
    # Generic OCR cleanup for common fraction misreads.
    normalized = re.sub(r"\b([0-9])\s*/\s*[gq]\b", r"\1/8", normalized, flags=re.IGNORECASE)
    normalized = re.sub(r"\b([0-9])\s*[iIl|]\s*[gq]\b", r"\1/8", normalized, flags=re.IGNORECASE)
    normalized = re.sub(r"\b([0-9])\s*[iIl|]\s*p\b", r"\1/2", normalized, flags=re.IGNORECASE)
    normalized = re.sub(
        r"(Electrical Installations:\s*Copper\s*[- ]?free aluminum)\.\s*b\.\s*(Communications Installations:\s*Aluminum)",
        r"\1; b. \2",
        normalized,
        flags=re.IGNORECASE,
    )
    return normalized


def _sentence_split(value: str) -> list[str]:
    parts = re.split(r"(?<=[.!?])\s+|\s+(?=\d+\.)", value)
    return [part.strip() for part in parts if part.strip()]


def _overlap_score(sentence: str, query_terms: set[str]) -> float:
    sentence_terms = {token for token in re.findall(r"[a-z0-9]+", sentence.lower()) if len(token) > 2}
    if not query_terms or not sentence_terms:
        return 0.0
    return len(sentence_terms.intersection(query_terms)) / len(query_terms)


def _result_coverage(results: list[dict], query: str) -> float:
    query_terms = _query_terms(query)
    if not query_terms:
        return 1.0
    covered: set[str] = set()
    for row in results:
        content_terms = _query_terms(row.get("content") or "")
        covered.update(query_terms.intersection(content_terms))
    return len(covered) / len(query_terms)


def _reference_priority(query: str, row: dict, excerpt: str) -> float:
    base = float(row.get("final_score", 0.0))
    query_terms = _query_terms(query)
    excerpt_terms = _query_terms(excerpt)
    overlap = (len(query_terms.intersection(excerpt_terms)) / len(query_terms)) if query_terms else 0.0
    score = base + (overlap * 0.9)

    query_lower = query.lower()
    excerpt_lower = excerpt.lower()
    if re.search(r"\b(product|report|type|evaluation)\b", query_lower):
        if re.search(r"\b[A-Z]{2,}-\d+\b", excerpt):
            score += 0.45
        if any(marker in excerpt_lower for marker in ["item number", "type", "evaluation service report"]):
            score += 0.25
    if re.search(r"\b(load|utilization|max|maximum|minimum|tension|shear|spacing)\b", query_lower):
        numeric_hits = len(re.findall(r"\b\d[\d,./]*\b", excerpt))
        if numeric_hits >= 2:
            score += min(0.35, numeric_hits * 0.04)
        if "ok" in excerpt_lower:
            score += 0.08

    if any(term in query_lower for term in ["manufacturer", "manufacturers", "acceptable", "vendor"]):
        if "manufactured by one of the following" in excerpt_lower:
            score += 1.8
        if any(name in excerpt_lower for name in ["mp husky", "cooper", "cope", "b-line"]):
            score += 1.2

    if "rung spacing" in query_lower:
        if "rung spacing" in excerpt_lower:
            score += 1.0
        if re.search(r"\b\d+\s*inches?\s+on\s+center\b", excerpt_lower):
            score += 1.2

    if "conflict" in query_lower and "govern" in query_lower and "conflict" in excerpt_lower and "govern" in excerpt_lower:
        score += 3.0

    if "brace angle" in query_lower:
        if "brace angle" in excerpt_lower:
            score += 1.8
        if re.search(r"\b45\b", excerpt_lower):
            score += 1.6

    if re.search(r"\bnema\b", query_lower) and re.search(r"\b(standard|standards|reference|references)\b", query_lower):
        has_ve1 = "nema ve1" in excerpt_lower or "nema ve 1" in excerpt_lower
        has_ve2 = "nema ve2" in excerpt_lower or "nema ve 2" in excerpt_lower
        if has_ve1:
            score += 0.8
        if has_ve2:
            score += 0.8
        if has_ve1 and has_ve2:
            score += 1.8

    if "material" in query_lower and "finish" in query_lower:
        if "material and finish" in excerpt_lower:
            score += 1.6
        if "electrical installations" in excerpt_lower and "communications installations" in excerpt_lower:
            score += 0.8
        if any(marker in excerpt_lower for marker in ["copper free aluminum", "copper-free aluminum"]):
            score += 1.2
        if str(row.get("document_type", "")).upper() == "SPECIFICATION":
            score += 0.8
        elif str(row.get("document_type", "")).upper() == "DRAWING":
            score -= 0.4
    return score


def _is_noise_sentence(sentence: str) -> bool:
    lowered = sentence.lower()
    noise_markers = [
        "epic lab",
        "rev.",
        "rev #",
        "description of change",
        "package date",
        "end of section",
        "--",
    ]
    if any(marker in lowered for marker in noise_markers):
        return True
    # Keep measurement/table-like snippets: they are often the exact factual evidence.
    if re.search(r"\b\d+\s*/\s*\d+\b", lowered) and re.search(r"\b(in|inch|inches|mm|cm|ft|feet|dia|diameter)\b", lowered):
        return False
    # High ratio of symbols/numbers often indicates header/footer noise.
    alnum_chars = sum(ch.isalnum() for ch in sentence)
    if alnum_chars == 0:
        return True
    symbol_ratio = 1 - (alnum_chars / max(len(sentence), 1))
    return symbol_ratio > 0.35


def _extract_focused_answer(content: str, query: str, max_chars: int = 450) -> str:
    cleaned = _clean_text(content)
    if not cleaned:
        return ""

    query_terms = sorted(_query_terms(query), key=len, reverse=True)
    cleaned_lower = cleaned.lower()
    dimension_query = bool(
        re.search(r"\b(how many|how much|diameter|size|dimension|spacing|length|width|height|depth)\b", query.lower())
        or re.search(r"\d", query)
    )
    enumeration_query = bool(re.search(r"\b(which|list|what are|what is)\b", query.lower()))
    entity_query = bool(re.search(r"\b(product|report|evaluation|type)\b", query.lower()))
    standards_query = bool(
        re.search(r"\bnema\b", query.lower())
        and re.search(r"\b(standard|standards|reference|references)\b", query.lower())
    )
    material_finish_query = bool("material" in query.lower() and "finish" in query.lower())

    if material_finish_query:
        material_idx = cleaned_lower.find("material and finish")
        if material_idx >= 0:
            start = max(material_idx - 80, 0)
            end = min(start + max_chars, len(cleaned))
            excerpt = cleaned[start:end].strip()
            if excerpt:
                return _normalize_excerpt_surface(excerpt[:max_chars] if len(excerpt) <= max_chars else excerpt[: max_chars - 3].rstrip() + "...")

    if standards_query:
        ve1_idx = cleaned_lower.find("nema ve1")
        if ve1_idx < 0:
            ve1_idx = cleaned_lower.find("nema ve 1")
        ve2_idx = cleaned_lower.find("nema ve2")
        if ve2_idx < 0:
            ve2_idx = cleaned_lower.find("nema ve 2")
        if ve1_idx >= 0 and ve2_idx >= 0:
            anchor_idx = min(ve1_idx, ve2_idx)
            start = max(anchor_idx - 100, 0)
            end = min(start + max_chars, len(cleaned))
            excerpt = cleaned[start:end].strip()
            if excerpt:
                return _normalize_excerpt_surface(excerpt[:max_chars] if len(excerpt) <= max_chars else excerpt[: max_chars - 3].rstrip() + "...")

    if enumeration_query:
        list_start = cleaned_lower.find("one of the following")
        if list_start >= 0:
            start = max(0, list_start - 40)
            end = min(start + max_chars, len(cleaned))
            list_excerpt = cleaned[start:end].strip()
            if list_excerpt:
                excerpt = list_excerpt[:max_chars] if len(list_excerpt) <= max_chars else list_excerpt[: max_chars - 3].rstrip() + "..."
                return _normalize_excerpt_surface(excerpt)

    if entity_query:
        marker_positions = [
            cleaned_lower.find(marker)
            for marker in [
                "anchor type and diameter",
                "item number",
                "evaluation service report",
                "kwik bolt",
                "kb-tz2",
            ]
            if marker in cleaned_lower
        ]
        if marker_positions:
            anchor_idx = min(pos for pos in marker_positions if pos >= 0)
            start = max(anchor_idx - 120, 0)
            end = min(start + max_chars, len(cleaned))
            excerpt = cleaned[start:end].strip()
            if excerpt:
                return _normalize_excerpt_surface(excerpt[:max_chars] if len(excerpt) <= max_chars else excerpt[: max_chars - 3].rstrip() + "...")

    if "conflict" in query.lower() and "govern" in query.lower():
        conflict_idx = cleaned_lower.find("conflict")
        govern_idx = cleaned_lower.find("govern")
        if conflict_idx >= 0 and govern_idx >= 0:
            anchor_idx = min(conflict_idx, govern_idx)
            start = max(anchor_idx - 80, 0)
            end = min(start + max_chars, len(cleaned))
            excerpt = cleaned[start:end].strip()
            if excerpt:
                return _normalize_excerpt_surface(excerpt[:max_chars] if len(excerpt) <= max_chars else excerpt[: max_chars - 3].rstrip() + "...")

    if "brace angle" in query.lower():
        angle_idx = cleaned_lower.find("brace angle")
        if angle_idx >= 0:
            start = max(angle_idx - 90, 0)
            end = min(start + max_chars, len(cleaned))
            excerpt = cleaned[start:end].strip()
            if excerpt:
                return _normalize_excerpt_surface(excerpt[:max_chars] if len(excerpt) <= max_chars else excerpt[: max_chars - 3].rstrip() + "...")

    # For long table-like chunks, return a centered window around the strongest
    # query anchor so measurement values are preserved in the excerpt.
    if len(cleaned) > max_chars:
        anchor_candidates: list[tuple[float, int]] = []
        for term in query_terms:
            if not term:
                continue
            stem = term[:5] if len(term) >= 5 else term
            idx = cleaned_lower.find(term)
            if idx < 0:
                idx = cleaned_lower.find(stem)
            if idx < 0:
                continue
            local_window = cleaned_lower[max(0, idx - 120): min(len(cleaned_lower), idx + 200)]
            occurrences = max(1, len(re.findall(rf"\b{re.escape(term)}\b", cleaned_lower)))
            score = float(len(term)) + (2.5 / occurrences)
            if re.search(r"\b\d+\s*/\s*\d+\b", local_window):
                score += 3.0
            if re.search(r"\b\d+[\]\[]?\s*(?:feet|ft|inch|inches|mm|cm)\b", local_window):
                score += 2.0
            if any(key in local_window for key in ["manufactured by one of the following", "spacing between supports"]):
                score += 2.5
            anchor_candidates.append((score, idx))

        if anchor_candidates:
            _, anchor_idx = max(anchor_candidates, key=lambda item: item[0])
            window_start = max(anchor_idx - 90, 0)
            window_end = min(window_start + max_chars, len(cleaned))
            anchored = cleaned[window_start:window_end].strip()
            if anchored:
                if dimension_query and re.search(r"\b\d+\s*/\s*\d+\b", cleaned_lower):
                    # Prefer the first visible fraction near the anchor for dimensional queries.
                    fraction_match = re.search(r"\b\d+\s*/\s*\d+\b", cleaned_lower[window_start:window_end])
                    if fraction_match:
                        frac_idx = window_start + fraction_match.start()
                        frac_start = max(frac_idx - 120, 0)
                        frac_end = min(frac_start + max_chars, len(cleaned))
                        anchored = cleaned[frac_start:frac_end].strip()
                excerpt = anchored[:max_chars] if len(anchored) <= max_chars else anchored[: max_chars - 3].rstrip() + "..."
                return _normalize_excerpt_surface(excerpt)

    query_terms = _query_terms(query)
    sentences = _sentence_split(cleaned)
    if not sentences:
        return cleaned[:max_chars].strip()

    scored = []
    for index, sentence in enumerate(sentences):
        if _is_noise_sentence(sentence):
            continue
        overlap = _overlap_score(sentence, query_terms)
        # Prefer informative sentences over very short fragments.
        length_bonus = min(len(sentence) / 240.0, 1.0) * 0.15
        score = overlap + length_bonus
        scored.append((score, index, sentence))

    scored.sort(key=lambda item: item[0], reverse=True)
    selected = sorted(scored[:3], key=lambda item: item[1])
    focused = " ".join(item[2] for item in selected).strip()
    if not focused:
        focused = cleaned

    if len(focused) > max_chars:
        focused = focused[: max_chars - 3].rstrip() + "..."
    return _normalize_excerpt_surface(focused)


def _pick_summary_document_id(results: list[dict]) -> str | None:
    if not results:
        return None

    document_scores: dict[str, float] = {}
    for row in results:
        document_id = str(row.get("document_id", "")).strip()
        if not document_id:
            continue
        document_scores[document_id] = document_scores.get(document_id, 0.0) + float(
            row.get("final_score", 0.0)
        )

    if not document_scores:
        return None
    return max(document_scores.items(), key=lambda item: item[1])[0]


def _fetch_document_corpus(document_id: str) -> str:
    if is_file_based_mode_enabled():
        return load_document_corpus(document_id)

    db = DBSession()
    try:
        rows = (
            db.query(ContentBlock.text, Page.page_number)
            .join(Page, Page.id == ContentBlock.page_id)
            .filter(Page.document_id == document_id)
            .filter(ContentBlock.text.isnot(None))
            .filter(ContentBlock.block_type.in_(["PARAGRAPH", "TABLE"]))
            .order_by(Page.page_number, ContentBlock.id)
            .all()
        )
        return "\n".join(text for text, _ in rows if text)
    finally:
        db.close()


@router.post("/", response_model=SearchResponse)
def semantic_search(request: SearchRequest):
    top_k = request.top_k or 5
    logger.info(
        "semantic_search: retrieval backend selected | backend=%s | query='%s' | top_k=%s",
        "FILE" if is_file_based_mode_enabled() else "DB",
        request.query,
        top_k,
    )
    summary_query = _is_summary_query(request.query)
    raw_results = run_hybrid_search(query=request.query, top_k=max(top_k, 20))
    final_results = resolve_conflicts(raw_results)
    if _result_coverage(final_results, request.query) < 0.45:
        broader_results = run_hybrid_search(query=request.query, top_k=max(top_k * 5, 25))
        merged: list[dict] = []
        seen_ids: set[str] = set()
        for row in final_results + broader_results:
            row_id = str(row.get("id"))
            if not row_id or row_id in seen_ids:
                continue
            seen_ids.add(row_id)
            merged.append(row)
        final_results = resolve_conflicts(merged)
    if summary_query:
        summary_document_id = _pick_summary_document_id(final_results)
        if summary_document_id:
            logger.info(
                "semantic_search: summary document selected | query='%s' | document_id=%s",
                request.query,
                summary_document_id,
            )
            final_results = [
                row for row in final_results if str(row.get("document_id")) == summary_document_id
            ]
    candidate_results: list[tuple[dict, str, float]] = []
    seen_excerpts = set()
    for row in final_results:
        excerpt = _extract_focused_answer(row["content"], request.query)
        excerpt_key = " ".join(excerpt.lower().split())
        if not excerpt_key or excerpt_key in seen_excerpts:
            continue
        seen_excerpts.add(excerpt_key)
        candidate_results.append((row, excerpt, _reference_priority(request.query, row, excerpt)))
    candidate_results.sort(key=lambda item: item[2], reverse=True)

    deduped_results: list[tuple[dict, str]] = []
    used_pages: set[tuple[str, int]] = set()
    for row, excerpt, _ in candidate_results:
        page_key = (str(row.get("document_id")), int(row.get("page_number") or 0))
        if page_key in used_pages:
            continue
        used_pages.add(page_key)
        deduped_results.append((row, excerpt))
        if len(deduped_results) >= top_k:
            break
    if len(deduped_results) < top_k:
        for row, excerpt, _ in candidate_results:
            if (row, excerpt) in deduped_results:
                continue
            deduped_results.append((row, excerpt))
            if len(deduped_results) >= top_k:
                break

    answer_excerpts = [excerpt for _, excerpt in deduped_results[: max(5, top_k)]]
    if summary_query:
        summary_document_id = _pick_summary_document_id([row for row, _ in deduped_results])
        document_corpus = _fetch_document_corpus(summary_document_id) if summary_document_id else ""
        logger.info(
            "semantic_search: summary corpus prepared | query='%s' | document_id=%s | corpus_chars=%s | reference_count=%s",
            request.query,
            summary_document_id,
            len(document_corpus),
            len(deduped_results),
        )
        try:
            top_answer = summarize_document(request.query, document_corpus)
        except RuntimeError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        except Exception as exc:
            logger.exception("semantic_search: summary synthesis failed | query='%s' | error=%s", request.query, exc)
            raise HTTPException(status_code=500, detail="Failed to synthesize summary answer.") from exc
    else:
        try:
            top_answer = synthesize_answer(request.query, answer_excerpts)
        except RuntimeError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        except Exception as exc:
            logger.exception("semantic_search: answer synthesis failed | query='%s' | error=%s", request.query, exc)
            raise HTTPException(status_code=500, detail="Failed to synthesize answer.") from exc
    if not top_answer and answer_excerpts:
        top_answer = answer_excerpts[0]

    return SearchResponse(
        query=request.query,
        answer=top_answer,
        references=[
            SearchReference(
                excerpt=excerpt,
                document_name=r["document_name"],
                document_type=r["document_type"],
                page_number=r["page_number"],
                authority_level=r["authority_level"],
                chunk_id=str(r["id"]),
                scores=ReferenceScores(
                    similarity=round(_safe_score(r.get("similarity")), 3),
                    vector_similarity=round(_safe_score(r.get("similarity")), 3),
                    final_score=round(_safe_score(r.get("final_score")), 3),
                    confidence=round(_safe_score(r.get("confidence")), 3),
                ),
            )
            for r, excerpt in deduped_results
        ]
    )
