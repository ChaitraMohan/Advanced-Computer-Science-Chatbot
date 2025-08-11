"""
chat_utils.py
Helper functions for chatbot interactions: logging, keyword highlighting, feedback.
Designed for research-grade chatbots with support for Streamlit and CSV logging.
"""

import csv
import os
import re

def log_chat(
    user_question,
    bot_response,
    mode,
    session_id,
    filename="logs/chat_history.csv",
    user_feedback=None,
    file_question=None,
):
    """
    Appends a chat turn to the CSV log file.

    Args:
        user_question (str): The user's question.
        bot_response (str): The chatbot's response.
        mode (str): 'CS' (Computer Science) or 'File' (file-based QA).
        session_id (str): Unique session identifier.
        filename (str): CSV file to append to.
        user_feedback (str or None): Optional user feedback/rating.
        file_question (str or None): Optional: Original file used, if any.
    """
    os.makedirs(os.path.dirname(filename), exist_ok=True)
    write_header = not os.path.isfile(filename)
    with open(filename, "a", newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        if write_header:
            writer.writerow([
                "session_id", "user_question", "bot_response", "mode",
                "user_feedback", "file_question"
            ])
        writer.writerow([
            session_id, user_question, bot_response, mode, user_feedback or "", file_question or ""
        ])

def extract_keywords(text, top_n=5):
    """
    Simple keyword extraction: returns a list of the top N most frequent non-trivial words.
    (Can be replaced with spaCy or nltk for more advanced needs.)

    Args:
        text (str): Text to extract keywords from.
        top_n (int): Number of keywords to return.

    Returns:
        List[str]: Top N keywords.
    """
    stopwords = set([
        "the", "is", "in", "of", "and", "to", "a", "for", "with", "on", "as", "an",
        "it", "that", "are", "be", "by", "if", "or", "from", "at", "which", "but",
        "this", "about", "was", "can", "all", "has", "will", "have"
    ])
    words = re.findall(r'\b[a-zA-Z]{4,}\b', text.lower())
    filtered = [w for w in words if w not in stopwords]
    freq = {}
    for w in filtered:
        freq[w] = freq.get(w, 0) + 1
    sorted_words = sorted(freq.items(), key=lambda item: item[1], reverse=True)
    return [w[0] for w in sorted_words[:top_n]]

def highlight_keywords(text, keywords):
    """
    Returns text with keywords highlighted for display in Streamlit (Markdown) or terminal.

    Args:
        text (str): The text to highlight.
        keywords (List[str]): List of keywords to highlight.

    Returns:
        str: Text with keywords highlighted using **bold** (for Markdown).
    """
    for kw in keywords:
        text = re.sub(f"\\b({re.escape(kw)})\\b", r"**\1**", text, flags=re.IGNORECASE)
    return text

# Optional: Feedback handling (can be called from Streamlit form)
def get_feedback_options():
    """
    Returns a list of feedback/rating options for the UI.

    Returns:
        List[dict]: Each dict has 'label' and 'value' keys for rating.
    """
    return [
        {"label": "😞 1 - Poor", "value": 1},
        {"label": "😐 2", "value": 2},
        {"label": "😶 3", "value": 3},
        {"label": "🙂 4", "value": 4},
        {"label": "😃 5 - Excellent", "value": 5}
    ]
