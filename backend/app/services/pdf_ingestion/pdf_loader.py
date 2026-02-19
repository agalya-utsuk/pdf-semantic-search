import fitz  # PyMuPDF

def load_pdf(pdf_path: str) -> fitz.Document:
    return fitz.open(pdf_path)

def detect_page_type(page: fitz.Page) -> str:
    if page.get_drawings():
        return "DRAWING"
    if page.get_images():
        return "IMAGE"
    return "TEXT"
