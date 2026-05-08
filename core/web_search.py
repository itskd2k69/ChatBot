from langchain_community.tools import DuckDuckGoSearchRun
from config import WEB_SEARCH_RESULTS


_search_tool = DuckDuckGoSearchRun()


def web_search(query: str) -> str:
    """
    Runs a DuckDuckGo search and returns top results as a string.
    No API key required.
    """
    try:
        results = _search_tool.run(query)
        return results if results else "No web results found."
    except Exception as e:
        return f"Web search failed: {str(e)}"