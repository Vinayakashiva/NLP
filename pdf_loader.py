"""
pdf_loader.py
=============
Utility to extract plain text from a PDF so it can be fed into the same
extraction pipeline as a .txt corpus.

Uses pdfplumber (handles normal, text-based PDFs). Falls back to OCR
(pytesseract + pdf2image) automatically if a page yields no extractable
text, which is typical for scanned/image-only PDFs.
"""

import pdfplumber


def extract_text_from_pdf(pdf_path: str) -> str:
    """
    Extract text from every page of a PDF and join it into one corpus string.
    Pages are separated by a blank line to keep spaCy's sentence
    segmentation clean at page boundaries.
    """
    pages_text = []
    needs_ocr_pages = []

    with pdfplumber.open(pdf_path) as pdf:
        for i, page in enumerate(pdf.pages):
            text = page.extract_text() or ""
            text = text.strip()
            if text:
                pages_text.append(text)
            else:
                pages_text.append("")  # placeholder, keep page order
                needs_ocr_pages.append(i)

    # Fallback OCR for pages with no extractable text (scanned/image PDFs)
    if needs_ocr_pages:
        try:
            import pytesseract
            from pdf2image import convert_from_path

            images = convert_from_path(pdf_path)
            for i in needs_ocr_pages:
                if i < len(images):
                    pages_text[i] = pytesseract.image_to_string(images[i]).strip()
        except Exception:
            # OCR tooling not available; leave those pages blank rather than failing.
            pass

    full_text = "\n\n".join(p for p in pages_text if p)
    return full_text


def load_corpus(path: str) -> str:
    """
    Load a text corpus from either a .pdf or a plain .txt file, based on
    the file extension. This is the single entry point main.py / app.py
    should call regardless of input type.
    """
    if path.lower().endswith(".pdf"):
        return extract_text_from_pdf(path)
    with open(path, "r", encoding="utf-8") as f:
        return f.read()
