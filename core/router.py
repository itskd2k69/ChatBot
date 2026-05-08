from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

ROUTER_PROMPT = ChatPromptTemplate.from_messages([
    (
        "system",
        """You are an intent classifier. Classify the user query into exactly one of these categories:

- "document"  → question about an uploaded document, book, file, or its contents.
                 Also use "document" if the conversation history shows the user was 
                 previously discussing a document and the new query is a follow-up 
                 (e.g. "can you explain that?", "give me more details", "how does it work?")
- "web"       → question needing current/real-time info (news, prices, weather, recent events)
- "general"   → general knowledge, coding, math, definitions, casual conversation
                 that has NO relation to any previously discussed document

Recent conversation history (for context):
{chat_history}

Reply with ONLY one word: document, web, or general. No explanation."""
    ),
    ("human", "{query}")
])


def get_intent(query: str, llm, chat_history: list = []) -> str:
    """
    Classifies query intent using a tiny LLM call.
    Passes chat history so follow-up questions stay in document context.
    Returns: 'document' | 'web' | 'general'
    """
    # Format last 3 turns of history as plain text for router
    history_text = ""
    if chat_history:
        recent = chat_history[-(6):]  # last 3 human+AI pairs
        for msg in recent:
            role = "Human" if msg.type == "human" else "AI"
            history_text += f"{role}: {msg.content}\n"

    chain = ROUTER_PROMPT | llm | StrOutputParser()
    result = chain.invoke({
        "query": query,
        "chat_history": history_text or "No previous conversation."
    }).strip().lower()

    # Extract just the keyword in case model adds extra text
    for intent in ("document", "web", "general"):
        if intent in result:
            return intent

    return "general"