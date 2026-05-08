import streamlit as st
import os
from dotenv import load_dotenv

from core.pipeline import RAGPipeline
from ingest.pdf_ingestor import ingest_pdf
from config import CHROMA_DIR
from core.vectorstore import is_valid_vectorstore, delete_vectorstore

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

    uploaded_file = st.file_uploader("Choose a PDF", type="pdf")

    if uploaded_file:
        if st.button("📥 Ingest Document", use_container_width=True):
            with st.spinner("Processing PDF... (embedding may take 15-30s)"):
                success, message = ingest_pdf(uploaded_file, pipeline=st.session_state.pipeline)

            if success:
                st.success(message)
                st.session_state.pipeline.reload_vectorstore()
                logger.info(f"PDF ingested: {uploaded_file.name}")
            else:
                st.error(message)
                logger.error(f"Ingestion failed: {message}")

    st.divider()

    # DB status
    if is_valid_vectorstore():
        st.success("✅ Document DB loaded")

        # Manual delete button
        if st.button("🗑️ Remove Document DB", use_container_width=True):
            delete_vectorstore(pipeline=st.session_state.pipeline)
            st.warning("Document DB removed.")
            logger.info("Vector store manually deleted by user.")
            st.rerun()
    else:
        st.warning("⚠️ No document DB — upload a PDF first")

    st.divider()

    # Intent legend
    st.markdown("**Intent badges:**")
    st.markdown("📄 `document` — from your PDF")
    st.markdown("🌐 `web` — from Tavily web search")
    st.markdown("🧠 `general` — from model knowledge")

    st.divider()

    if st.button("🧹 Clear Chat History", use_container_width=True):
        st.session_state.messages = []
        st.session_state.pipeline.memory.clear()
        logger.info("Chat history cleared by user.")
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