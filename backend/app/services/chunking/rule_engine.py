import re

RULES = {
    "REQUIREMENT": re.compile(r"\b(shall|must|required)\b", re.I),
    "PROCEDURE": re.compile(r"\b(install|provide|apply|ensure)\b", re.I),
    "DEFINITION": re.compile(r"\b(is defined as|means)\b", re.I),
    "STANDARD_REFERENCE": re.compile(r"\b(NEMA|ASTM|UL|ACI|IEEE)\b", re.I),
}

def detect_chunk_type(text: str) -> str:
    for chunk_type, pattern in RULES.items():
        if pattern.search(text):
            return chunk_type
    return "GENERAL"
