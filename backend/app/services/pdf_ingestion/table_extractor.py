import camelot

def extract_tables(pdf_path: str, page_number: int):
    try:
        tables = camelot.read_pdf(
            pdf_path,
            pages=str(page_number),
            flavor="stream"
        )
        return [t.df.to_string(index=False) for t in tables]
    except Exception:
        return []
