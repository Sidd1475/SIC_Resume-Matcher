"""
pdf_parser.py
-------------
Extracts plain text from PDF resumes using pdfplumber.

pdfplumber handles multi-column layouts better than PyPDF2 and returns
clean Unicode text suitable for NLP downstream processing.
"""

import pdfplumber


def extract_text_from_pdf(pdf_path: str) -> str:
    """
    Extract all text from a PDF file at the given path.

    Args:
        pdf_path: Absolute or relative path to the PDF file.

    Returns:
        A single string with all extracted text, pages separated by newlines.

    Raises:
        FileNotFoundError: If the PDF path does not exist.
    """
    full_text = []

    with pdfplumber.open(pdf_path) as pdf:
        for page in pdf.pages:
            page_text = page.extract_text()
            if page_text:
                full_text.append(page_text)

    return "\n".join(full_text)


def extract_text_from_uploaded_file(uploaded_file) -> str:
    """
    Extract text from a Streamlit UploadedFile (BytesIO-like) object.

    Args:
        uploaded_file: streamlit.runtime.uploaded_file_manager.UploadedFile

    Returns:
        Extracted text string.
    """
    full_text = []

    with pdfplumber.open(uploaded_file) as pdf:
        for page in pdf.pages:
            page_text = page.extract_text()
            if page_text:
                full_text.append(page_text)

    return "\n".join(full_text)
