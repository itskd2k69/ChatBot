import os
import logging
import tempfile
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from core.vectorstore import create_vectorstore
from config import CHUNK_SIZE, CHUNK_OVERLAP

logger = logging.getLogger(__name__)


def ingest_pdf(uploaded_file, pipeline=None) -> tuple[bool, str]:
    """
    pipeline: pass RAGPipeline instance so old Chroma connection 
              is released before deletion.
    """
    tmp_path = None
    try:
        logger.info(f"Starting ingestion: {uploaded_file.name}")

        # Release old vectorstore connection before overwriting DB
        if pipeline is not None and pipeline.vectorstore is not None:
            try:
                pipeline.vectorstore._client.reset()
                logger.info("Old Chroma client released before new ingest.")
            except Exception as e:
                logger.warning(f"Could not release old Chroma client: {e}")
            pipeline.vectorstore = None
            pipeline.retriever = None

        import gc
        gc.collect()

        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
            tmp.write(uploaded_file.read())
            tmp_path = tmp.name
        logger.info(f"Temp file written: {tmp_path}")

        loader = PyPDFLoader(tmp_path)
        docs = loader.load()
        logger.info(f"PDF loaded: {len(docs)} pages")

        if not docs:
            msg = "PDF loaded but no content extracted. Is the PDF scanned/image-based?"
            logger.error(msg)
            return False, msg

        splitter = RecursiveCharacterTextSplitter(
            chunk_size=CHUNK_SIZE,
            chunk_overlap=CHUNK_OVERLAP
        )
        chunks = splitter.split_documents(docs)
        logger.info(f"Split into {len(chunks)} chunks.")

        if not chunks:
            msg = "Splitting produced no chunks. Document may be too short."
            logger.error(msg)
            return False, msg

        logger.info("Embedding and storing chunks (may take 15-30s)...")
        create_vectorstore(chunks)

        msg = f"Ingested {len(chunks)} chunks from {len(docs)} pages."
        logger.info(msg)
        return True, msg

    except RuntimeError as e:
        logger.error(f"Embedding failed: {e}")
        return False, str(e)

    except Exception as e:
        logger.exception(f"Unexpected ingestion error: {e}")
        return False, f"Ingestion failed: {str(e)}"

    finally:
        if tmp_path and os.path.exists(tmp_path):
            os.remove(tmp_path)
            logger.info("Temp file cleaned up.")