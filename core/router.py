import logging
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

logger = logging.getLogger(__name__)

ROUTER_PROMPT = ChatPromptTemplate.from_messages([
    (
        "system",
        """You are a strict intent classifier. Classify the user query into exactly one category.

CATEGORY RULES — apply in this exact order:

1. "web" → Use this if the query involves ANY of:
   - Sports results, scores, match winners, player stats (IPL, cricket, football, etc.)
   - News, current events, recent happenings
   - Weather, stock prices, exchange rates
   - Anything that happened "today", "yesterday", "this week", "recently", "latest"
   - Who won, who lost, what happened in a recent event
   - Any question where the answer changes day to day

2. "document" → Use this if the query involves:
   - Questions about an uploaded file, PDF, book, or document
   - Follow-up questions about something previously discussed FROM a document
   - "what does the document say", "according to the file", etc.
   - If recent chat history shows user was discussing a document, treat follow-ups as "document"

3. "general" → Use this ONLY if:
   - Pure general knowledge (definitions, history, science concepts)
   - Coding help, math, explanations
   - Casual conversation with NO reference to current events or documents

IMPORTANT:
- Sports + "yesterday/today/recently/latest" = ALWAYS "web"
- News + current events = ALWAYS "web"  
- When in doubt between "web" and "general", choose "web"

Recent conversation (for follow-up context):
{chat_history}

Reply with ONLY one word: web, document, or general."""
    ),
    ("human", "{query}")
])


def get_intent(query: str, llm, chat_history: list = []) -> str:
    """
    Classifies query intent.
    Returns: 'document' | 'web' | 'general'
    """
    # Format last 3 turns for context
    history_text = ""
    if chat_history:
        recent = chat_history[-6:]
        for msg in recent:
            role = "Human" if msg.type == "human" else "AI"
            history_text += f"{role}: {msg.content}\n"

    chain = ROUTER_PROMPT | llm | StrOutputParser()

    result = chain.invoke({
        "query": query,
        "chat_history": history_text or "No previous conversation."
    }).strip().lower()

    logger.info(f"Router raw output: '{result}'")

    # Extract keyword — model sometimes adds punctuation
    for intent in ("document", "web", "general"):
        if intent in result:
            logger.info(f"Intent classified as: '{intent}'")
            return intent

    # Default fallback
    logger.warning(f"Router returned unexpected output: '{result}'. Defaulting to 'general'.")
    return "general"