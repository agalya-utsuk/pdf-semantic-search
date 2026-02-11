import re

NUMERIC_PATTERN = re.compile(
    r"(?P<value>\d+(\.\d+)?)\s*(?P<unit>mm|cm|m|in|ft|kg|lb|kN)?",
    re.I
)

def extract_numeric_entities(text: str):
    entities = []

    for match in NUMERIC_PATTERN.finditer(text):
        entities.append({
            "value": float(match.group("value")),
            "unit": match.group("unit"),
            "context": text[max(0, match.start()-20):match.end()+20]
        })

    return entities
