import logging
import os
from typing import Any

import fitz

logger = logging.getLogger("uvicorn.error")


def _lazy_imports() -> tuple[Any, Any] | tuple[None, None]:
    """
    Keep OCR dependencies optional at runtime.
    If imports fail, OCR is skipped without breaking ingestion.
    """
    try:
        from PIL import Image
        import pytesseract

        # Optional explicit binary path for environments where PATH differs
        # between terminal and app runtime (e.g., IDE launch agents).
        tesseract_cmd = os.getenv("TESSERACT_CMD", "").strip()
        if tesseract_cmd:
            pytesseract.pytesseract.tesseract_cmd = tesseract_cmd

        return Image, pytesseract
    except Exception:
        logger.warning(
            "ocr_extractor: OCR dependencies unavailable; skipping OCR extraction",
            exc_info=True,
        )
        return None, None


def extract_page_ocr_text(
    page: fitz.Page,
    *,
    dpi: int = 220,
    min_confidence: float = 45.0,
    max_chars: int = 6000,
) -> dict[str, Any] | None:
    """
    OCR a full page image and return normalized text with confidence.
    Returns None when OCR is unavailable or no usable text is found.
    """
    Image, pytesseract = _lazy_imports()
    if Image is None or pytesseract is None:
        return None

    try:
        scale = max(dpi / 72.0, 1.0)
        matrix = fitz.Matrix(scale, scale)
        pix = page.get_pixmap(matrix=matrix, alpha=False)
        image = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)

        data = pytesseract.image_to_data(image, output_type=pytesseract.Output.DICT)
        words: list[str] = []
        confidences: list[float] = []

        raw_texts = data.get("text", [])
        raw_confs = data.get("conf", [])
        for text, conf in zip(raw_texts, raw_confs):
            token = (text or "").strip()
            if not token:
                continue
            try:
                conf_value = float(conf)
            except Exception:
                conf_value = -1.0
            if conf_value < 0:
                continue
            words.append(token)
            confidences.append(conf_value)

        if not words:
            return None

        average_conf = sum(confidences) / len(confidences) if confidences else 0.0
        if average_conf < min_confidence:
            return None

        text = " ".join(words).strip()
        if not text:
            return None
        if len(text) > max_chars:
            text = text[:max_chars].rstrip() + "..."

        return {
            "text": text,
            "confidence": round(average_conf / 100.0, 4),
            "bbox": {"x0": 0, "y0": 0, "x1": page.rect.width, "y1": page.rect.height},
        }
    except Exception:
        logger.warning("ocr_extractor: failed to OCR page; skipping", exc_info=True)
        return None
