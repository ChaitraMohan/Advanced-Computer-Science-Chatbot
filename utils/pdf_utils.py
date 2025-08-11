"""
pdf_utils.py
Utility functions for extracting text from uploaded PDF and TXT files.
Designed for integration with Streamlit chatbots and other document-based NLP apps.
"""

import PyPDF2

def extract_text_from_pdf(pdf_file):
    """
    Extracts and returns text from a PDF file object.

    Args:
        pdf_file: A file-like object (e.g., from Streamlit uploader).

    Returns:
        str: Extracted text from all PDF pages concatenated.
    """
    text = ""
    try:
        reader = PyPDF2.PdfReader(pdf_file)
        for page_num, page in enumerate(reader.pages):
            page_text = page.extract_text()
            if page_text:
                text += page_text + "\n"
            else:
                text += f"\n[Warning: No extractable text on page {page_num + 1}]\n"
    except Exception as e:
        text = f"[Error reading PDF: {e}]"
    return text.strip()

def extract_text_from_txt(txt_file):
    """
    Extracts and returns text from a TXT file object.

    Args:
        txt_file: A file-like object (e.g., from Streamlit uploader).

    Returns:
        str: The full text content of the TXT file.
    """
    try:
        # txt_file.read() returns bytes, so decode if needed
        content = txt_file.read()
        if isinstance(content, bytes):
            return content.decode('utf-8', errors='ignore')
        return content
    except Exception as e:
        return f"[Error reading TXT file: {e}]"
