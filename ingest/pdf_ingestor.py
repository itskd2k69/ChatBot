import os
import logging
import tempfile
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from core.vectorstore import create_vectorstore
from config import CHUNK_SIZE, CHUNK_OVERLAP

logger = logging.getLogger(__name__)


def ingest_pdf(uploaded_file) -> tuple[bool, str]:
    """
    Takes a Streamlit UploadedFile object.
    Loads → splits → embeds → stores in ChromaDB.

    Returns:
        (success: bool, message: str)
    """
    tmp_path = None
    try:
        logger.info(f"Starting ingestion for file: {uploaded_file.name}")

        # Step 1 — Write to temp file
        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
            tmp.write(uploaded_file.read())
            tmp_path = tmp.name
        logger.info(f"Temp file written: {tmp_path}")

        # Step 2 — Load PDF
        loader = PyPDFLoader(tmp_path)
        docs = loader.load()
        logger.info(f"PDF loaded: {len(docs)} pages extracted")

        if not docs:
            msg = "PDF loaded but no content extracted. Is the PDF scanned/image-based?"
            logger.error(msg)
            return False, msg

        # Step 3 — Split into chunks
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=CHUNK_SIZE,
            chunk_overlap=CHUNK_OVERLAP
        )
        chunks = splitter.split_documents(docs)
        logger.info(f"Document split into {len(chunks)} chunks")

        if not chunks:
            msg = "Splitting produced no chunks. Document may be too short."
            logger.error(msg)
            return False, msg

        # Step 4 — Embed and store
        logger.info("Starting embedding and vector store creation (may take 15-30s on first call)...")
        create_vectorstore(chunks)
        logger.info("Vector store created and persisted successfully.")

        msg = f"Ingested {len(chunks)} chunks from {len(docs)} pages."
        logger.info(msg)
        return True, msg

    except RuntimeError as e:
        # Comes from RobustHFEmbeddings after all retries fail
        logger.error(f"Embedding failed: {e}")
        return False, str(e)

    except Exception as e:
        logger.exception(f"Unexpected ingestion error: {e}")
        return False, f"Ingestion failed: {str(e)}"

    finally:
        if tmp_path and os.path.exists(tmp_path):
            os.remove(tmp_path)
            logger.info("Temp file cleaned up.")