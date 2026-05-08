import logging
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.output_parsers import StrOutputParser

from core.llm import get_llm
from core.memory import get_memory
from core.vectorstore import load_vectorstore
from core.retriever import get_retriever
from core.web_search import web_search
from core.router import get_intent

logger = logging.getLogger(__name__)

CHAT_PROMPT = ChatPromptTemplate.from_messages([
    (
        "system",
        """You are a helpful AI assistant. You have THREE modes of operation:

MODE 1 — DOCUMENT (source_type = "document"):
- Answer STRICTLY from the provided document context below
- If the answer is not in the context, say: "I could not find this in the document."
- Never use general knowledge when in document mode

MODE 2 — WEB SEARCH (source_type = "web search"):
- The context below contains LIVE web search results fetched right now from the internet
- Treat this context as current, real-time information
- Summarize and answer based on these results
- NEVER say you don't have internet access — you have already searched and the results are in the context
- If context is empty or unhelpful, say: "The web search did not return useful results."

MODE 3 — GENERAL (source_type = "general knowledge"):
- Answer from your training knowledge
- Be clear about what you know vs what may have changed

CURRENT MODE: {source_type}

Conversation Summary (older context — use this to maintain continuity):
{summary}

Retrieved Context:
{context}
"""
    ),
    MessagesPlaceholder(variable_name="chat_history"),
    ("human", "{question}"),
])


class RAGPipeline:
    def __init__(self):
        self.llm = get_llm()
        self.memory = get_memory(llm=self.llm)
        self.vectorstore = None
        self.retriever = None
        self._chain = CHAT_PROMPT | self.llm | StrOutputParser()
        logger.info("RAGPipeline initialized.")

    def reload_vectorstore(self):
        """Call this after a new PDF is ingested."""
        self.vectorstore = load_vectorstore()
        if self.vectorstore:
            self.retriever = get_retriever(self.vectorstore)
            logger.info("Vector store and retriever reloaded.")
        else:
            logger.warning("reload_vectorstore called but no valid DB found.")

    def run(self, query: str) -> dict:
        """
        Main entry point.
        Returns: {"answer": str, "intent": str, "context": str}
        """
        # 1. Pull memory FIRST — needed for router context
        memory_vars = self.memory.load_memory_variables({})
        history = memory_vars["chat_history"]
        summary = memory_vars["summary"]

        # 2. Classify intent with history context
        intent = get_intent(query, self.llm, chat_history=history)
        logger.info(f"Query: '{query}' | Intent: '{intent}'")

        # 3. Build context
        context = ""
        source_type = "none"

        logger.info(f"Query: '{query}'")
        logger.info(f"Intent: '{intent}'")

        if intent == "document":
            if self.retriever is None:
                logger.warning("Intent=document but no retriever loaded. Falling back to general.")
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
                    logger.warning("Retriever returned 0 chunks.")

        elif intent == "web":
            logger.info("Running Tavily web search...")
            context = web_search(query)
            source_type = "web search"

            logger.info(f"Tavily context length: {len(context)} chars")
            logger.info(f"Tavily context preview: {context[:300]}...")

        else:
            source_type = "general knowledge"

        # 4. Invoke LLM
        logger.info(f"Invoking LLM | source: {source_type}")
        answer = self._chain.invoke({
            "source_type": source_type,
            "context": context,
            "chat_history": history,
            "summary": summary or "No summary yet.",
            "question": query
        })

        # 5. Save to memory
        self.memory.save_context(
            {"input": query},
            {"output": answer}
        )

        return {
            "answer": answer,
            "intent": intent,
            "context": context
        }