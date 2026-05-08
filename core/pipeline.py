from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.output_parsers import StrOutputParser

from core.llm import get_llm
from core.memory import get_memory
from core.vectorstore import load_vectorstore
from core.retriever import get_retriever
from core.web_search import web_search
from core.router import get_intent
import logging


# ── Prompt ────────────────────────────────────────────────────────────────────

CHAT_PROMPT = ChatPromptTemplate.from_messages([
    (
        "system",
        """You are a helpful AI assistant with three capabilities:
1. Answering questions from an uploaded document (RAG)
2. Searching the web for real-time information
3. Answering from your own general knowledge

Rules:
- If context is from a document, base your answer strictly on it. If the answer isn't there, say so.
- If context is from a web search, summarize it and mention it's from the web.
- If no context is provided, answer from general knowledge.
- Never fabricate sources or facts.
- Be concise and clear.

Source type: {source_type}

Context:
{context}
"""
    ),
    MessagesPlaceholder(variable_name="chat_history"),
    ("human", "{question}"),
])


# ── Pipeline class ─────────────────────────────────────────────────────────────

class RAGPipeline:
    def __init__(self):
        self.llm = get_llm()
        self.memory = get_memory()
        self.vectorstore = None
        self.retriever = None
        self._chain = CHAT_PROMPT | self.llm | StrOutputParser()

    def reload_vectorstore(self):
        """Call this after a new PDF is ingested."""
        self.vectorstore = load_vectorstore()
        if self.vectorstore:
            self.retriever = get_retriever(self.vectorstore)

    def run(self, query: str) -> dict:
        """
        Main entry point.
        Returns: {"answer": str, "intent": str, "context": str}
        """
        logger = logging.getLogger(__name__)

        # 1. Pull memory FIRST — needed for router context
        history = self.memory.load_memory_variables({})["chat_history"]
        logger.info(f"Chat history turns in memory: {len(history)}")

        # 2. Classify intent with history context
        intent = get_intent(query, self.llm, chat_history=history)
        logger.info(f"Query: '{query}' → Intent: '{intent}'")

        # 3. Build context based on intent
        context = ""
        source_type = "none"

        if intent == "document":
            if self.retriever is None:
                logger.warning("Intent was 'document' but no vector store loaded. Falling back to general.")
                intent = "general"
                source_type = "general knowledge (no document loaded)"
            else:
                docs = self.retriever.invoke(query)
                if docs:
                    context = "\n\n".join([
                        f"[Page {d.metadata.get('page', '?')}]: {d.page_content}"
                        for d in docs
                    ])
                    source_type = "document"
                    logger.info(f"Retrieved {len(docs)} chunks from vector store.")
                else:
                    source_type = "document (no relevant chunks found)"
                    logger.warning("Retriever returned 0 chunks for query.")

        elif intent == "web":
            logger.info("Running web search...")
            context = web_search(query)
            source_type = "web search"
            logger.info("Web search completed.")

        else:
            source_type = "general knowledge"
            logger.info("No retrieval needed — general query.")

        # 4. Invoke LLM
        logger.info(f"Invoking LLM with source_type='{source_type}'...")
        answer = self._chain.invoke({
            "source_type": source_type,
            "context": context,
            "chat_history": history,
            "question": query
        })
        logger.info("LLM response received.")

        # 5. Save to memory
        self.memory.save_context(
            {"input": query},
            {"output": answer}
        )
        logger.info("Turn saved to memory.")

        return {
            "answer": answer,
            "intent": intent,
            "context": context
        }