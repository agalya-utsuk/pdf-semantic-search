def build_chunks(blocks: list[str], max_length: int = 500):
    chunks = []
    current = ""

    for text in blocks:
        if len(current) + len(text) > max_length:
            chunks.append(current.strip())
            current = text
        else:
            current += " " + text

    if current.strip():
        chunks.append(current.strip())

    return chunks
