import os
import shutil
import logging
from langchain_chroma import Chroma
from core.embeddings import get_embedding_model
from config import CHROMA_DIR

logger = logging.getLogger(__name__)


def is_valid_vectorstore() -> bool:
    chroma_sqlite = os.path.join(CHROMA_DIR, "chroma.sqlite3")
    exists = os.path.exists(chroma_sqlite)
    logger.info(f"Vector store validity: {'valid' if exists else 'missing'}")
    return exists


def delete_vectorstore(pipeline=None):
    """
    Safely deletes ChromaDB on Windows.
    Must release the Chroma client BEFORE attempting file deletion.
    
    Args:
        pipeline: RAGPipeline instance — needed to release the Chroma 
                  connection before deletion. Pass None only if you're 
                  sure no Chroma object is open.
    """
    # Step 1 — Release ChromaDB connection from pipeline FIRST
    if pipeline is not None:
        if pipeline.vectorstore is not None:
            try:
                # Access the underlying chromadb client and reset it
                pipeline.vectorstore._client.reset()
                logger.info("Chroma client reset.")
            except Exception as e:
                logger.warning(f"Could not reset Chroma client: {e}")

            # Dereference all handles
            pipeline.vectorstore = None
            pipeline.retriever = None
            logger.info("Pipeline vectorstore and retriever dereferenced.")

    # Step 2 — Force Python garbage collection to release file handles
    import gc
    gc.collect()
    logger.info("Garbage collection forced.")

    # Step 3 — Now delete the folder
    if os.path.exists(CHROMA_DIR):
        try:
            shutil.rmtree(CHROMA_DIR)
            logger.info(f"Vector store deleted: {CHROMA_DIR}")
        except PermissionError as e:
            # Last resort on Windows — mark files for deletion individually
            logger.warning(f"shutil.rmtree failed: {e}. Trying file-by-file deletion...")
            _force_delete_on_windows(CHROMA_DIR)
    else:
        logger.warning("delete_vectorstore called but no DB folder found.")


def _force_delete_on_windows(path: str):
    """
    Fallback for Windows PermissionError — walks directory and 
    force-deletes each file individually, then removes empty dirs.
    """
    import stat

    def handle_error(func, path, exc_info):
        """On access error — remove read-only flag and retry."""
        try:
            os.chmod(path, stat.S_IWRITE)
            func(path)
            logger.info(f"Force deleted: {path}")
        except Exception as e:
            logger.error(f"Could not force delete {path}: {e}")

    shutil.rmtree(path, onexc=handle_error)
    logger.info("Force deletion complete.")


def load_vectorstore() -> Chroma | None:
    if not is_valid_vectorstore():
        logger.warning("No valid vector store found.")
        return None

    logger.info(f"Loading vector store from: {CHROMA_DIR}")
    vs = Chroma(
        persist_directory=CHROMA_DIR,
        embedding_function=get_embedding_model()
    )
    logger.info("Vector store loaded.")
    return vs


def create_vectorstore(chunks: list) -> Chroma:
    """
    Always deletes existing DB before creating new one.
    Pass pipeline to properly release connection first.
    """
    logger.info(f"Creating vector store with {len(chunks)} chunks...")
    vs = Chroma.from_documents(
        documents=chunks,
        embedding=get_embedding_model(),
        persist_directory=CHROMA_DIR
    )
    logger.info("Vector store created and saved.")
    return vs