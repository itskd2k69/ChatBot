import os
import logging
from tavily import TavilyClient
from config import WEB_SEARCH_RESULTS

logger = logging.getLogger(__name__)

_client = None


def _get_client() -> TavilyClient:
    global _client
    if _client is None:
        api_key = os.getenv("TAVILY_API_KEY")
        if not api_key:
            raise ValueError("TAVILY_API_KEY not found in .env")
        _client = TavilyClient(api_key=api_key)
        logger.info("Tavily client initialized.")
    return _client


def web_search(query: str) -> str:
    """
    Searches the web using Tavily.
    Free tier: 1000 searches/month.
    Returns top results as formatted string.
    """
    try:
        logger.info(f"Tavily search: '{query}'")
        client = _get_client()

        response = client.search(
            query=query,
            max_results=WEB_SEARCH_RESULTS,
            include_answer=True,        # Tavily generates a direct answer too
            search_depth="basic"        # "basic" uses fewer credits than "advanced"
        )

        parts = []

        # Include Tavily's direct answer if available
        if response.get("answer"):
            parts.append(f"Direct Answer: {response['answer']}")

        # Include individual search results
        for i, result in enumerate(response.get("results", []), 1):
            parts.append(
                f"[Source {i}] {result.get('title', 'No title')}\n"
                f"URL: {result.get('url', '')}\n"
                f"Content: {result.get('content', '')}"
            )

        if not parts:
            return "No web results found."

        final = "\n\n".join(parts)
        logger.info(f"Tavily returned {len(response.get('results', []))} results.")
        return final

    except Exception as e:
        logger.error(f"Tavily search failed: {e}")
        return f"Web search failed: {str(e)}"