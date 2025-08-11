# utils/__init__.py

"""
Utility module for Chatbot project.
Provides PDF/text extraction, chat helpers, and logging utilities.
"""

from .pdf_utils import extract_text_from_pdf, extract_text_from_txt
from .chat_utils import log_chat, highlight_keywords

__all__ = [
    "extract_text_from_pdf",
    "extract_text_from_txt",
    "log_chat",
    "highlight_keywords",
]
