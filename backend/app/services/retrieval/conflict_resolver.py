def resolve_conflicts(results):
    """
    Keep the most relevant hit for duplicate content.
    Authority/document type are used as tie-breakers only.
    """

    resolved = {}
    for row in results:
        key = " ".join((row["content"] or "").lower().split())

        if key not in resolved:
            resolved[key] = row
            continue

        existing = resolved[key]

        if row["similarity"] > existing["similarity"]:
            resolved[key] = row
        elif (
            row["similarity"] == existing["similarity"]
            and row["authority_level"] < existing["authority_level"]
        ):
            resolved[key] = row
        elif (
            row["similarity"] == existing["similarity"]
            and row["authority_level"] == existing["authority_level"]
            and row["document_type"] == "SPECIFICATION"
            and existing["document_type"] != "SPECIFICATION"
        ):
            resolved[key] = row

    return list(resolved.values())
