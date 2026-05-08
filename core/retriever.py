from langchain_chroma import Chroma
from langchain_core.vectorstores import VectorStoreRetriever
from config import MMR_K, MMR_FETCH_K, MMR_LAMBDA


def get_retriever(vectorstore: Chroma) -> VectorStoreRetriever:
    """
    MMR retriever — balances relevance + diversity in results.
    """
    return vectorstore.as_retriever(
        search_type="mmr",
        search_kwargs={
            "k": MMR_K,
            "fetch_k": MMR_FETCH_K,
            "lambda_mult": MMR_LAMBDA
        }
    )