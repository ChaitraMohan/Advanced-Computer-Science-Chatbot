# app.py

import os
import uuid
import base64
import datetime as dt
from io import BytesIO
from typing import Dict, Any

import pandas as pd
import streamlit as st
import openai
from dotenv import load_dotenv

from utils.pdf_utils import extract_text_from_pdf, extract_text_from_txt
from utils.chat_utils import log_chat, extract_keywords, highlight_keywords

# ========= Setup =========
# I read the API key from .env so I don't hard-code secrets.
# Try Streamlit Secrets first (Cloud)
api_key = st.secrets.get("OPENAI_API_KEY", None)

# Fall back to .env if running locally
if not api_key:
    load_dotenv()
    api_key = os.getenv("OPENAI_API_KEY", "")

if not api_key:
    st.error("OPENAI_API_KEY is not set. Add it in Streamlit Secrets (Cloud) or .env (local).")
else:
    openai.api_key = api_key
    
# I keep all brand assets in /static to make deployment predictable.
FAVICON_PATH = "static/favicon.png"
LOGO_PATH   = "static/logo.png"
HERO_PATH   = "static/hero.png"

# I set basic page metadata early so Streamlit builds the layout once.
st.set_page_config(
    page_title="Advanced Computer Science Chatbot",
    page_icon=FAVICON_PATH if os.path.exists(FAVICON_PATH) else "💻",
    layout="wide",  # wide layout plays nicer with the hero and chat width
)

# ========= CSS (polished layout + footer fix) =========
# I centralize visual tweaks in CSS so the Python stays focused on behavior.
st.markdown("""
<style>
:root{
  --radius-xl: 18px;
  --border: 1px solid rgba(0,0,0,.06);
  --shadow: 0 10px 30px rgba(0,0,0,.08);
}

/* Make sure the content never hides under the fixed footer */
.stApp, .main, .block-container {
  padding-bottom: 64px !important; /* leave space for the footer height */
}

main .block-container {max-width: 980px; padding-top: .8rem;}
h1, h2, h3 { letter-spacing: .2px; }

/* Chat bubbles: I keep the voice legible and the spacing calm. */
.stChatMessage { padding: .25rem .25rem; }
.stChatMessage .stMarkdown { font-size: .98rem; line-height: 1.6; }
.stChatMessage[data-testid="stChatMessageUser"] > div {
  background: #f7f8fb; border: var(--border);
  border-radius: 16px; padding: 12px 14px;
}
.stChatMessage[data-testid="stChatMessageAssistant"] > div {
  background: #f9fbff; border: var(--border);
  border-radius: 16px; padding: 12px 14px;
}

/* Sidebar buttons: full width reduces fiddly clicks. */
section[data-testid="stSidebar"] .stButton>button { width: 100%; }

/* Footer: fixed, subtle, and readable. Give it a high z-index so it stays visible. */
.app-footer {
  position: fixed; left: 0; right: 0; bottom: 0;
  padding: 8px 12px; text-align: center;
  font-size: .85rem; color: #7a7a7a;
  background: rgba(255,255,255,.9);
  -webkit-backdrop-filter: blur(6px);
  backdrop-filter: blur(6px);
  border-top: var(--border);
  z-index: 10000; /* ensure it sits above Streamlit containers */
}

/* Hero container: completely transparent so only the image is visible. */
.hero {
  width: 100%;
  display: flex;
  align-items: center;
  justify-content: center;
  padding: clamp(14px, 2.8vw, 22px);
  margin: 8px 0 14px 0;
  background: transparent !important;
  border: none !important;
  box-shadow: none !important;
}

/* Hero image: I ensure it never crops, only scales down. */
.hero img {
  max-width: 100%;
  max-height: 500px;     /* visual height control */
  height: auto;
  object-fit: contain;   /* keep full image visible */
  display: block;
  background: transparent !important;
  filter: none !important;
}

@media (max-width: 768px){
  .hero { min-height: 160px; }
  .hero img { max-height: 160px; }
}
</style>
""", unsafe_allow_html=True)

# ========= Session / Multichat =========
# I keep all chat state in st.session_state so every rerun is consistent.
def _init_state():
    if "chats" not in st.session_state:
        cid = str(uuid.uuid4())
        st.session_state.chats = {
            cid: {
                "id": cid,
                "title": "New chat",
                "mode": "CS",       # "CS" or "File"
                "messages": [],
                "file_name": "",
                "doc_text": "",
            }
        }
        st.session_state.active_chat_id = cid
    if "ui_mode" not in st.session_state:
        st.session_state.ui_mode = "Ask about Advanced Computer Science"
    if "prev_ui_mode" not in st.session_state:
        st.session_state.prev_ui_mode = st.session_state.ui_mode
    _refresh_index()

def _refresh_index():
    # I maintain quick lookups for the sidebar chat picker.
    st.session_state.chat_ids    = list(st.session_state.chats.keys())
    st.session_state.chat_titles = [st.session_state.chats[c]["title"] for c in st.session_state.chat_ids]

def _chat() -> Dict[str, Any]:
    # I always act against the currently active chat.
    return st.session_state.chats[st.session_state.active_chat_id]

def _new_chat(start_mode="CS", title=None):
    # I start a fresh chat and switch the session to it immediately.
    nid = str(uuid.uuid4())
    st.session_state.chats[nid] = {
        "id": nid,
        "title": title or f"Chat {len(st.session_state.chats)+1}",
        "mode": start_mode,
        "messages": [],
        "file_name": "",
        "doc_text": "",
    }
    st.session_state.active_chat_id = nid
    _refresh_index()

def _delete_chat():
    # I never leave the user without at least one chat.
    if len(st.session_state.chats) > 1:
        del st.session_state.chats[st.session_state.active_chat_id]
        st.session_state.active_chat_id = next(iter(st.session_state.chats.keys()))
        _refresh_index()

def _rename_chat(new_title: str):
    st.session_state.chats[st.session_state.active_chat_id]["title"] = new_title
    _refresh_index()

def _add_msg(role: str, content: str, keywords=None):
    # I store keywords with each assistant message for lightweight highlighting.
    _chat()["messages"].append({
        "role": role,
        "content": content,
        "keywords": keywords or [],
        "ts": dt.datetime.utcnow().isoformat()
    })

_init_state()

# ========= OpenAI helpers =========
# I constrain model choices to stable chat models that work with max_tokens.
SAFE_MODELS = [m for m in ["gpt-4o-mini", "gpt-4o", "gpt-3.5-turbo"] if m]

def _list_models():
    # I prefer listing available models, but fall back gracefully offline.
    try:
        available = {m.id for m in openai.models.list().data}
        return [m for m in SAFE_MODELS if m in available] or SAFE_MODELS
    except Exception:
        return SAFE_MODELS

def _safe_chat(messages, model_name, temperature=0.2, max_tokens=700):
    # I centralize error handling so user flow isn’t interrupted by API blips.
    try:
        resp = openai.chat.completions.create(
            model=model_name,
            messages=messages,
            temperature=temperature,
            max_tokens=max_tokens,  # supported by selected chat models
        )
        return resp.choices[0].message.content.strip()
    except Exception as e:
        st.error(f"OpenAI error: {e}")
        return "⚠️ I hit a temporary issue calling the model. Please try again."

def _cs_or_general(user_text: str, model_name: str, temp: float) -> str:
    """
    I answer any CS question (from fundamentals to advanced), respond briefly to greetings,
    and decline non-CS topics with a consistent message.
    """
    system_prompt = (
        "You are a helpful expert in COMPUTER SCIENCE. "
        "If the user's message is a greeting or farewell (hi/hello/thanks/etc.), respond warmly and briefly.\n\n"
        "If the message is about computer science at ANY level (definitions to advanced), provide a clear, accurate answer. "
        "Topics include algorithms & data structures, programming languages & compilers, operating systems, architecture, "
        "databases, networks, distributed systems, software engineering, AI/ML, security/cryptography, cloud, and theory.\n\n"
        "If the message is NOT related to computer science or computing/IT, reply exactly: "
        "'Sorry, I am designed to answer only Computer Science questions.'"
    )
    return _safe_chat(
        messages=[{"role": "system", "content": system_prompt},
                  {"role": "user", "content": user_text}],
        model_name=model_name,
        temperature=temp,
        max_tokens=700,
    )

# ========= File QA (simple, cached full-text) =========
# I cap the captured characters to avoid oversized prompts for huge files.
MAX_DOC_CHARS = 300_000

@st.cache_data(show_spinner=False)
def _cached_extract(file_bytes: bytes, name: str) -> str:
    """
    I parse PDFs and TXTs into plain text once, and cache the result for this session.
    Caching keeps the app responsive when the user asks many questions about the same file.
    """
    if not file_bytes:
        return ""
    if name.lower().endswith(".pdf"):
        text = extract_text_from_pdf(BytesIO(file_bytes))
    else:
        text = extract_text_from_txt(BytesIO(file_bytes))
    if text and len(text) > MAX_DOC_CHARS:
        text = text[:MAX_DOC_CHARS]
    return text or ""

def _answer_from_full_text(doc_text: str, user_text: str, model_name: str, temp: float) -> str:
    """
    I try to answer strictly from the uploaded file; if nothing is found,
    I provide a short summary of the file and general CS context so the user always gets value.
    """
    if not doc_text.strip():
        general = _cs_or_general(user_text, model_name=model_name, temp=temp)
        return (
            "ℹ️ *No extractable text was found in the uploaded file.*\n\n"
            f"**General context:**\n{general}"
        )

    strict_prompt = (
        "You must answer using ONLY the following document. "
        "If the answer cannot be found or safely inferred from the document, reply exactly: 'NOT_FOUND'.\n\n"
        f"--- DOCUMENT START ---\n{doc_text}\n--- DOCUMENT END ---\n\n"
        f"User question: {user_text}\n"
        "Answer:"
    )
    strict = _safe_chat(
        messages=[
            {"role": "system", "content": "Answer strictly from the uploaded file."},
            {"role": "user", "content": strict_prompt},
        ],
        model_name=model_name,
        temperature=temp,
        max_tokens=700,
    )

    if strict.strip().upper().startswith("NOT_FOUND"):
        summary_prompt = (
            "Summarize the document below in 4–6 bullet points focusing on central topics, "
            "key findings, and any methods/steps mentioned. Keep it concise.\n\n"
            f"--- DOCUMENT ---\n{doc_text}\n--- END ---"
        )
        summary = _safe_chat(
            messages=[{"role": "system", "content": "You summarize documents clearly."},
                      {"role": "user", "content": summary_prompt}],
            model_name=model_name,
            temperature=0.2,
            max_tokens=300,
        )
        general = _cs_or_general(user_text, model_name=model_name, temp=temp)
        return (
            "📝 *The exact answer wasn’t found in the uploaded file.*\n\n"
            f"**Brief summary of your file:**\n{summary}\n\n"
            f"**General context (outside the file):**\n{general}"
        )
    return strict

# ========= Sidebar =========
with st.sidebar:
    # I show the logo at the top for a consistent brand anchor.
    if os.path.exists(LOGO_PATH):
        st.image(LOGO_PATH, use_container_width=True)
    st.markdown("### Advanced CS Chatbot")

    # I expose stable model choices and let the user control creativity.
    models = _list_models()
    model = st.selectbox("OpenAI model", models, index=0)
    temperature = st.slider("Creativity (temperature)", 0.0, 1.0, 0.2, 0.1)

    # Switching modes starts a new chat; I preserve previous chats for later.
    st.session_state.ui_mode = st.radio(
        "Choose Mode",
        ["Ask about Advanced Computer Science", "Ask about a File"],
        index=0 if st.session_state.ui_mode.startswith("Ask about Advanced") else 1,
        key="ui_mode_radio",
    )
    if st.session_state.ui_mode != st.session_state.prev_ui_mode:
        start_mode = "CS" if st.session_state.ui_mode.startswith("Ask about Advanced") else "File"
        _new_chat(start_mode=start_mode, title=f"{'CS' if start_mode=='CS' else 'File'} chat")
        st.session_state.prev_ui_mode = st.session_state.ui_mode
        st.rerun()

    st.markdown("---")
    st.subheader("Chats")
    # I let the user switch, create, delete, and rename chats quickly.
    ids    = st.session_state.chat_ids
    titles = st.session_state.chat_titles
    cur_id = st.session_state.active_chat_id
    cur_ix = ids.index(cur_id) if cur_id in ids else 0
    chosen = st.selectbox("Switch chat", titles, index=cur_ix)
    st.session_state.active_chat_id = ids[titles.index(chosen)]

    colA, colB = st.columns(2)
    with colA:
        if st.button("➕ New chat"):
            start_mode = "CS" if st.session_state.ui_mode.startswith("Ask about Advanced") else "File"
            _new_chat(start_mode)
            st.rerun()
    with colB:
        if st.button("🗑️ Delete chat"):
            _delete_chat()
            st.rerun()

    new_title = st.text_input("Rename chat", value=st.session_state.chats[st.session_state.active_chat_id]["title"])
    if st.button("Rename"):
        _rename_chat(new_title)
        st.rerun()

    st.markdown("---")
    st.subheader("Session Feedback")
    st.radio(
        "How was your experience?",
        ["😞 1 - Poor", "😐 2", "😶 3", "🙂 4", "😃 5 - Excellent"],
        index=4,
        key="session_feedback",
    )

    # I provide a one-click export so the user can analyze transcripts later.
    st.markdown("---")
    if st.button("Export All Chats (CSV)"):
        rows = []
        for cid2, chat2 in st.session_state.chats.items():
            for m in chat2["messages"]:
                rows.append({
                    "chat_id": cid2,
                    "chat_title": chat2["title"],
                    "mode": chat2["mode"],
                    "file_name": chat2.get("file_name", ""),
                    "ts": m.get("ts", ""),
                    "role": m["role"],
                    "content": m["content"]
                })
        df = pd.DataFrame(rows)
        st.download_button(
            "Download chats.csv",
            df.to_csv(index=False).encode("utf-8"),
            file_name="chats.csv",
            mime="text/csv"
        )

# ========= Hero (shown only before first message) =========
c = _chat()
st.markdown(
    """
    <h1 style='text-align: center;'>
        Advanced Computer Science Chatbot
    </h1>
    """,
    unsafe_allow_html=True
)

def _render_hero_img(path: str):
    # I render the hero image only when the thread is empty, so focus stays on the chat once it starts.
    if not os.path.exists(path):
        return
    ext = "png" if path.lower().endswith(".png") else "jpeg"
    with open(path, "rb") as f:
        b64 = base64.b64encode(f.read()).decode("utf-8")
    st.markdown(
        f"""
<div class="hero">
  <img src="data:image/{ext};base64,{b64}" alt="Hero banner"/>
</div>
""",
        unsafe_allow_html=True,
    )

if len(c["messages"]) == 0:
    _render_hero_img(HERO_PATH)
    st.info("Start by asking a question below or upload a file to query it.")

# Keep the chat mode aligned with the sidebar unless a file is attached.
target_mode = "CS" if st.session_state.ui_mode.startswith("Ask about Advanced") else "File"
if not (c["mode"] == "File" and c.get("file_name")):
    c["mode"] = target_mode

# ========= File mode: upload once, hide uploader =========
# I lock each chat to a single file so questions remain coherent.
if c["mode"] == "File":
    if not c.get("file_name"):
        uploaded = st.file_uploader(
            "Upload a PDF or TXT (this chat will be locked to this file)",
            type=["pdf", "txt"],
            key=f"upl_{c['id']}"
        )
        if uploaded is not None:
            file_bytes = uploaded.getvalue()
            c["file_name"] = uploaded.name
            with st.spinner("Extracting text…"):
                c["doc_text"] = _cached_extract(file_bytes, uploaded.name)
            if c["doc_text"]:
                st.success(f"Using file: **{uploaded.name}**.")
            else:
                st.warning("No extractable text found. You can still ask questions; I’ll provide helpful context.")
    else:
        st.success(f"Using file: **{c['file_name']}**.")
        st.caption("To use a different file, create **New chat** and upload there.")

# ========= Render messages =========
# I display past turns first so the user sees context, then I add the composer.
for m in c["messages"]:
    avatar = LOGO_PATH if m["role"] == "assistant" and os.path.exists(LOGO_PATH) else ("👤" if m["role"] == "user" else None)
    with st.chat_message(m["role"], avatar=avatar):
        text = highlight_keywords(m["content"], m.get("keywords", []))
        if c["mode"] == "File" and m["role"] == "assistant" and c.get("file_name"):
            st.caption(f"Reply based on: {c['file_name']}")
        st.markdown(text)

# ========= Composer =========
# I disable the composer until a file exists in File mode to avoid confusion.
can_type = (c["mode"] == "CS") or (c["mode"] == "File" and bool(c.get("file_name")))
placeholder = (
    "Type your question…" if c["mode"] == "CS"
    else ("Ask about your file…" if c.get("file_name") else "Upload a file to start…")
)
user_prompt = st.chat_input(placeholder, disabled=not can_type)

if user_prompt:
    # I render the user's turn immediately for snappy feedback.
    _add_msg("user", user_prompt)
    with st.chat_message("user", avatar="👤"):
        st.markdown(user_prompt)

    # I answer either from general CS knowledge or strictly from the uploaded file.
    with st.chat_message("assistant", avatar=LOGO_PATH if os.path.exists(LOGO_PATH) else None):
        if c["mode"] == "CS":
            reply = _cs_or_general(user_prompt, model_name=model, temp=temperature)
        else:
            reply = _answer_from_full_text(c.get("doc_text", ""), user_text=user_prompt, model_name=model, temp=temperature)
        st.markdown(reply)

    # I store keywords for lightweight visual emphasis and log every turn for research.
    kws = extract_keywords(reply)
    _add_msg("assistant", reply, keywords=kws)

    log_chat(
        user_prompt,
        reply,
        c["mode"],
        st.session_state.active_chat_id,
        user_feedback=st.session_state.get("session_feedback"),
        file_question=c.get("file_name", None),
    )

# ========= Footer =========
# I keep the attribution subtle and always visible; the CSS above reserves bottom space and lifts z-index.
st.markdown(
    """
    <div class="app-footer">
      Powered by OpenAI • Designed by <strong>Chaitra Shetty</strong>
    </div>
    """,
    unsafe_allow_html=True,
)
