import os
import logging
from langchain_cohere import CohereEmbeddings
from config import EMBEDDING_MODEL

logger = logging.getLogger(__name__)

# Cohere's best free embedding model
# 1024 dimensions, multilingual, reliable API
COHERE_EMBEDDING_MODEL = "embed-english-v3.0"


def get_embedding_model() -> CohereEmbeddings:
    """
    Uses Cohere Embedding API.
    Free tier: 1000 calls/min — no cold starts, no PyTorch needed.
    Model: embed-english-v3.0 (1024-dim, strong semantic quality)
    """
    api_key = os.getenv("COHERE_API_KEY")
    if not api_key:
        raise ValueError("COHERE_API_KEY not found in .env")

    logger.info(f"Embedding model initialized: Cohere/{COHERE_EMBEDDING_MODEL}")

    return CohereEmbeddings(
        cohere_api_key=api_key,
        model=COHERE_EMBEDDING_MODEL
    )