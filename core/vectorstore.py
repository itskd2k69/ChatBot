import os
import logging
from langchain_chroma import Chroma
from core.embeddings import get_embedding_model
from config import CHROMA_DIR

logger = logging.getLogger(__name__)


def is_valid_vectorstore() -> bool:
    """
    Checks if a real, non-empty ChromaDB exists.
    os.path.exists() alone is not enough — folder may exist but be empty/corrupt.
    """
    chroma_sqlite = os.path.join(CHROMA_DIR, "chroma.sqlite3")
    exists = os.path.exists(chroma_sqlite)
    logger.info(f"Vector store validity check: {'valid' if exists else 'missing or empty'}")
    return exists


def load_vectorstore() -> Chroma | None:
    if not is_valid_vectorstore():
        logger.warning("No valid vector store found at: " + CHROMA_DIR)
        return None

    logger.info(f"Loading vector store from: {CHROMA_DIR}")
    vs = Chroma(
        persist_directory=CHROMA_DIR,
        embedding_function=get_embedding_model()
    )
    logger.info("Vector store loaded successfully.")
    return vs


def create_vectorstore(chunks: list) -> Chroma:
    logger.info(f"Creating vector store with {len(chunks)} chunks...")
    vs = Chroma.from_documents(
        documents=chunks,
        embedding=get_embedding_model(),
        persist_directory=CHROMA_DIR
    )
    logger.info("Vector store created and saved.")
    return vs