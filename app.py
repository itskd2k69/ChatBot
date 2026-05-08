import streamlit as st
import os
from dotenv import load_dotenv

from core.pipeline import RAGPipeline
from ingest.pdf_ingestor import ingest_pdf
from config import CHROMA_DIR

import asyncio
import sys

if sys.platform == "win32":
    asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())


load_dotenv()

# ── Logging setup ──────────────────────────────────────────────────────────────
import logging

from core.logger import setup_logging
setup_logging()
logger = logging.getLogger(__name__)




# ── Page config ────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="RAG Chatbot",
    page_icon="🤖",
    layout="centered"
)
st.title("🤖 RAG Chatbot")
st.caption("Chat with your documents · Search the web · Ask anything")

# ── Session state init ─────────────────────────────────────────────────────────
if "pipeline" not in st.session_state:
    pipeline = RAGPipeline()
    # Load existing DB if present from a previous session
    if os.path.exists(CHROMA_DIR):
        pipeline.reload_vectorstore()
    st.session_state.pipeline = pipeline

if "messages" not in st.session_state:
    st.session_state.messages = []  # {role, content, intent}

# ── Sidebar — PDF Upload ───────────────────────────────────────────────────────
with st.sidebar:
    st.header("📄 Document Upload")
    st.write("Upload a PDF to enable document Q&A")

    uploaded_file = st.file_uploader("Choose a PDF", type="pdf")

    if uploaded_file:
        if st.button("📥 Ingest Document", use_container_width=True):
            with st.spinner("Processing PDF..."):
                success, message = ingest_pdf(uploaded_file)

            if success:
                st.success(message)
                # Reload vectorstore in pipeline after ingestion
                st.session_state.pipeline.reload_vectorstore()
            else:
                st.error(message)

    st.divider()

    from core.vectorstore import is_valid_vectorstore

    if is_valid_vectorstore():
        st.success("✅ Document DB loaded")
    else:
        st.warning("⚠️ No document DB yet — upload a PDF first")

    st.divider()

    # Intent legend
    st.markdown("**Intent badges:**")
    st.markdown("📄 `document` — answered from your PDF")
    st.markdown("🌐 `web` — answered from web search")
    st.markdown("🧠 `general` — answered from model knowledge")

    if st.button("🗑️ Clear Chat History", use_container_width=True):
        st.session_state.messages = []
        st.session_state.pipeline.memory.clear()
        st.rerun()

# ── Chat display ───────────────────────────────────────────────────────────────
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.write(msg["content"])
        if msg["role"] == "assistant" and "intent" in msg:
            intent_icon = {"document": "📄", "web": "🌐", "general": "🧠"}.get(msg["intent"], "🤖")
            st.caption(f"{intent_icon} Source: `{msg['intent']}`")

# ── Chat input ─────────────────────────────────────────────────────────────────
if query := st.chat_input("Ask me anything..."):

    # Show user message
    st.session_state.messages.append({"role": "user", "content": query})
    with st.chat_message("user"):
        st.write(query)

    # Run pipeline
    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            result = st.session_state.pipeline.run(query)

        st.write(result["answer"])
        intent_icon = {"document": "📄", "web": "🌐", "general": "🧠"}.get(result["intent"], "🤖")
        st.caption(f"{intent_icon} Source: `{result['intent']}`")

    # Save assistant message
    st.session_state.messages.append({
        "role": "assistant",
        "content": result["answer"],
        "intent": result["intent"]
    })