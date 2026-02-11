import fitz


def extract_text_blocks(page: fitz.Page):
    blocks = []
    raw_blocks = page.get_text("dict")["blocks"]

    for block in raw_blocks:
        if block["type"] != 0:  # non-text
            continue

        text = ""
        max_font = 0

        for line in block["lines"]:
            for span in line["spans"]:
                text += span["text"] + " "
                max_font = max(max_font, span["size"])

        if text.strip():
            blocks.append({
                "text": text.strip(),
                "bbox": block["bbox"],
                "font_size": max_font,
                "confidence": 1.0
            })

    return blocks
