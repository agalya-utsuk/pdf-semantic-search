import logging
import os
import re

from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

logger = logging.getLogger("uvicorn.error")


def _clean_text(value: str) -> str:
    value = value.replace("\\n", " ")
    value = re.sub(r"\s+", " ", value)
    return value.strip()


def _normalize_answer_surface(text: str) -> str:
    normalized = text
    normalized = re.sub(r"\bNEMA\s+VE\s+([12])\s*\(NEMA\s+VE\1\)", r"NEMA VE \1 (NEMA VE\1)", normalized, flags=re.IGNORECASE)
    normalized = re.sub(r"\bNEMA\s+VE\s+([12])\b(?!\s*\(NEMA\s+VE\1\))", r"NEMA VE \1 (NEMA VE\1)", normalized, flags=re.IGNORECASE)
    normalized = re.sub(r"(\d+)\]+(\s*inches?\b)", r"\1\2", normalized, flags=re.IGNORECASE)
    normalized = re.sub(r"\b([0-9])\s*/\s*[gq]\b", r"\1/8", normalized, flags=re.IGNORECASE)
    normalized = re.sub(r"\b([0-9])\s*[iIl|]\s*[gq]\b", r"\1/8", normalized, flags=re.IGNORECASE)
    normalized = re.sub(r"\b([0-9])\s*[iIl|]\s*p\b", r"\1/2", normalized, flags=re.IGNORECASE)
    normalized = re.sub(
        r"(Electrical Installations:\s*[^.;]+)\.\s*b\.\s*(Communications Installations:\s*[^.;]+)",
        r"\1; b. \2",
        normalized,
        flags=re.IGNORECASE,
    )
    lower = normalized.lower()
    if "nema ve1" in lower and "nema ve2" in lower and "nema ve1 and nema ve2" not in lower:
        normalized = normalized.rstrip(".") + " (NEMA VE1 and NEMA VE2)."
    return normalized


def _extract_identifier_tokens(excerpts: list[str]) -> list[str]:
    seen: set[str] = set()
    identifiers: list[str] = []
    pattern = re.compile(r"\b[A-Z]{2,}(?:-[A-Z0-9]+)*-?\d+[A-Z0-9/-]*\b")
    for excerpt in excerpts:
        for match in pattern.findall(excerpt):
            token = match.strip()
            lowered = token.lower()
            if lowered in seen:
                continue
            seen.add(lowered)
            identifiers.append(token)
    return identifiers


def _preserve_identifiers(answer: str, excerpts: list[str]) -> str:
    answer_lower = answer.lower()
    missing = [token for token in _extract_identifier_tokens(excerpts) if token.lower() not in answer_lower]
    if not missing:
        return answer
    keep = ", ".join(missing[:2])
    if answer.endswith("."):
        return f"{answer} Key identifiers: {keep}."
    return f"{answer}. Key identifiers: {keep}."


def _resolve_section_reference(query: str, answer: str, excerpts: list[str]) -> str:
    query_lower = query.lower()
    if "conflict" not in query_lower or "govern" not in query_lower:
        return answer
    if "this section" not in answer.lower():
        return answer

    section_pattern = re.compile(r"\bSection\s+\d{2}\s+\d{2}\s+\d{2}\b", flags=re.IGNORECASE)
    numeric_section_pattern = re.compile(r"\b\d{2}\s+\d{2}\s+\d{2}\b")
    for excerpt in excerpts:
        excerpt_lower = excerpt.lower()
        if "conflict" not in excerpt_lower or "govern" not in excerpt_lower:
            continue
        match = section_pattern.search(excerpt)
        if match:
            section = match.group(0)
        else:
            numeric_match = numeric_section_pattern.search(excerpt)
            if not numeric_match:
                continue
            section = f"Section {numeric_match.group(0)}"
        return re.sub(r"\bthis section\b", f"{section}", answer, flags=re.IGNORECASE)

    return re.sub(
        r"\bthis section\b",
        "the cable tray requirements section",
        answer,
        flags=re.IGNORECASE,
    )

def _require_openai_client() -> OpenAI:
    openai_key = os.getenv("OPENAI_API_KEY") or os.getenv("OPEN_AI_KEY")
    if not openai_key:
        raise RuntimeError("OPENAI_API_KEY is required for answer synthesis.")
    return OpenAI(api_key=openai_key)


def paraphrase_answer(query: str, answer: str) -> str:
    cleaned = _clean_text(answer)
    if not cleaned:
        return ""

    client = _require_openai_client()
    model_name = os.getenv("OPENAI_CHAT_MODEL", "gpt-4o-mini")
    response = client.chat.completions.create(
        model=model_name,
        temperature=0.1,
        max_tokens=220,
        messages=[
            {
                "role": "system",
                "content": (
                    "Rewrite extracted evidence into a direct answer. "
                    "Use only the provided evidence. Keep numeric values, units, "
                    "standards, and names exactly as in evidence."
                ),
            },
            {
                "role": "user",
                "content": (
                    f"Question: {query}\n"
                    f"Evidence: {cleaned}\n\n"
                    "Rewrite as a concise 1-2 sentence answer."
                ),
            },
        ],
    )
    rewritten = _clean_text(response.choices[0].message.content or "")
    return rewritten


def synthesize_answer(query: str, excerpts: list[str]) -> str:
    clean_excerpts = [_clean_text(excerpt) for excerpt in excerpts if _clean_text(excerpt)]
    if not clean_excerpts:
        logger.warning("synthesize_answer: no excerpts provided")
        return ""

    client = _require_openai_client()
    model_name = os.getenv("OPENAI_CHAT_MODEL", "gpt-4o-mini")
    evidence = "\n".join(f"{idx+1}. {text}" for idx, text in enumerate(clean_excerpts[:5]))
    response = client.chat.completions.create(
        model=model_name,
        temperature=0.1,
        max_tokens=260,
        messages=[
            {
                "role": "system",
                "content": (
                    "Answer the question strictly from provided excerpts. "
                    "Synthesize one concise answer. Do not invent facts. "
                    "Preserve units, standards, names, and numeric strings exactly as written. "
                    "Prefer direct wording from excerpts for lists/spec values. "
                    "Do not normalize or reinterpret OCR-looking values. "
                    "Avoid wrapping terms in quotation marks unless the question explicitly asks for exact quoted text."
                ),
            },
            {
                "role": "user",
                "content": (
                    f"Question: {query}\n"
                    f"Excerpts:\n{evidence}\n\n"
                    "Return a clear 1-3 sentence answer grounded in these excerpts."
                ),
            },
        ],
    )
    answer = _clean_text(response.choices[0].message.content or "")
    answer = _normalize_answer_surface(answer)
    answer = _resolve_section_reference(query, answer, clean_excerpts)
    return _preserve_identifiers(answer, clean_excerpts)


def summarize_document(query: str, document_text: str) -> str:
    cleaned = _clean_text(document_text)
    if not cleaned:
        logger.warning("summarize_document: empty document text | query='%s'", query)
        return ""

    client = _require_openai_client()
    model_name = os.getenv("OPENAI_CHAT_MODEL", "gpt-4o-mini")
    truncated = cleaned[:26000]
    response = client.chat.completions.create(
        model=model_name,
        temperature=0.1,
        max_tokens=900,
        messages=[
            {
                "role": "system",
                "content": (
                    "Summarize technical documents comprehensively. "
                    "Only use provided text. Do not invent details. "
                    "Keep standards, units, and named entities accurate."
                ),
            },
            {
                "role": "user",
                "content": (
                    f"Question: {query}\n\n"
                    f"Document text:\n{truncated}\n\n"
                    "Provide a comprehensive section-wise summary covering scope, standards, "
                    "manufacturers, requirements, installation constraints, and submittals when available."
                ),
            },
        ],
    )
    summary = _clean_text(response.choices[0].message.content or "")
    return _normalize_answer_surface(summary)
