import fitz


def extract_images(page: fitz.Page):
    images = []

    for img in page.get_images(full=True):
        images.append({
            "xref": img[0],
            "meta": img
        })

    return images
