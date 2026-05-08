import os
import sqlite3
import logging
from datetime import datetime
from langchain_core.messages import HumanMessage, AIMessage, BaseMessage
from config import MEMORY_WINDOW, SUMMARY_THRESHOLD

logger = logging.getLogger(__name__)

DB_PATH = "memory.db"


class PersistentSummaryMemory:
    """
    Memory strategy:
    - SQLite stores every message permanently
    - Every SUMMARY_THRESHOLD messages → summarize → append to running summary
    - LLM receives: running summary + last MEMORY_WINDOW raw messages
    """

    def __init__(self, llm, session_id: str = "default"):
        self.llm = llm
        self.session_id = session_id
        self._init_db()
        logger.info(f"Memory initialized for session: {session_id}")

    def _init_db(self):
        """Create tables if they don't exist."""
        with sqlite3.connect(DB_PATH) as conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS messages (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id TEXT NOT NULL,
                    role TEXT NOT NULL,
                    content TEXT NOT NULL,
                    timestamp TEXT NOT NULL
                )
            """)
            conn.execute("""
                CREATE TABLE IF NOT EXISTS summaries (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id TEXT NOT NULL,
                    summary TEXT NOT NULL,
                    message_count INTEGER NOT NULL,
                    timestamp TEXT NOT NULL
                )
            """)
            conn.commit()
        logger.info("SQLite memory DB ready.")

    def _save_message(self, role: str, content: str):
        """Save a single message to SQLite."""
        with sqlite3.connect(DB_PATH) as conn:
            conn.execute(
                "INSERT INTO messages (session_id, role, content, timestamp) VALUES (?, ?, ?, ?)",
                (self.session_id, role, content, datetime.now().isoformat())
            )
            conn.commit()

    def _get_all_messages(self) -> list[dict]:
        """Get all messages for current session."""
        with sqlite3.connect(DB_PATH) as conn:
            rows = conn.execute(
                "SELECT role, content FROM messages WHERE session_id = ? ORDER BY id",
                (self.session_id,)
            ).fetchall()
        return [{"role": r[0], "content": r[1]} for r in rows]

    def _get_message_count(self) -> int:
        with sqlite3.connect(DB_PATH) as conn:
            count = conn.execute(
                "SELECT COUNT(*) FROM messages WHERE session_id = ?",
                (self.session_id,)
            ).fetchone()[0]
        return count

    def _get_latest_summary(self) -> str:
        """Get the most recent running summary."""
        with sqlite3.connect(DB_PATH) as conn:
            row = conn.execute(
                "SELECT summary FROM summaries WHERE session_id = ? ORDER BY id DESC LIMIT 1",
                (self.session_id,)
            ).fetchone()
        return row[0] if row else ""

    def _get_total_summarized_count(self) -> int:
        """How many messages have already been summarized."""
        with sqlite3.connect(DB_PATH) as conn:
            row = conn.execute(
                "SELECT SUM(message_count) FROM summaries WHERE session_id = ?",
                (self.session_id,)
            ).fetchone()
        return row[0] or 0

    def _generate_summary(self, messages: list[dict], existing_summary: str) -> str:
        """Use LLM to summarize a batch of messages."""
        logger.info(f"Generating summary for {len(messages)} messages...")

        conversation_text = "\n".join([
            f"{m['role'].upper()}: {m['content']}" for m in messages
        ])

        prompt = f"""You are summarizing a conversation for memory compression.

Existing summary so far:
{existing_summary if existing_summary else "None — this is the first summary."}

New conversation to add to the summary:
{conversation_text}

Write a concise updated summary that captures:
- Key topics discussed
- Important facts or answers given
- Any documents referenced and their content
- Any decisions or conclusions reached

Keep it under 300 words. Be factual and specific."""

        response = self.llm.invoke(prompt)
        summary = response.content.strip()
        logger.info("Summary generated successfully.")
        return summary

    def _maybe_summarize(self):
        """
        Check if we've accumulated enough new messages to trigger summarization.
        Triggers every SUMMARY_THRESHOLD new messages since last summary.
        """
        total_messages = self._get_message_count()
        already_summarized = self._get_total_summarized_count()
        unsummarized = total_messages - already_summarized

        logger.info(
            f"Memory check — total: {total_messages}, "
            f"summarized: {already_summarized}, "
            f"unsummarized: {unsummarized}"
        )

        if unsummarized >= SUMMARY_THRESHOLD:
            # Get exactly the unsummarized messages
            all_msgs = self._get_all_messages()
            batch = all_msgs[already_summarized: already_summarized + unsummarized]

            existing_summary = self._get_latest_summary()
            new_summary = self._generate_summary(batch, existing_summary)

            with sqlite3.connect(DB_PATH) as conn:
                conn.execute(
                    "INSERT INTO summaries (session_id, summary, message_count, timestamp) VALUES (?, ?, ?, ?)",
                    (self.session_id, new_summary, unsummarized, datetime.now().isoformat())
                )
                conn.commit()

            logger.info(f"Summary saved. Covered {unsummarized} new messages.")

    def load_memory_variables(self, _: dict) -> dict:
        """
        Returns memory for LLM:
        - Running summary (compressed older context)
        - Last MEMORY_WINDOW raw messages (recent exact context)
        """
        summary = self._get_latest_summary()
        all_msgs = self._get_all_messages()

        # Last N raw messages as LangChain message objects
        recent = all_msgs[-(MEMORY_WINDOW * 2):]
        history = []
        for m in recent:
            if m["role"] == "human":
                history.append(HumanMessage(content=m["content"]))
            else:
                history.append(AIMessage(content=m["content"]))

        logger.info(
            f"Memory loaded — summary: {'yes' if summary else 'none'}, "
            f"recent messages: {len(history)}"
        )
        return {
            "chat_history": history,
            "summary": summary
        }

    def save_context(self, inputs: dict, outputs: dict):
        """Save human + AI turn to SQLite, then check if summarization needed."""
        self._save_message("human", inputs["input"])
        self._save_message("ai", outputs["output"])
        logger.info("Turn saved to SQLite.")
        self._maybe_summarize()

    def clear(self):
        """Clear all messages and summaries for current session."""
        with sqlite3.connect(DB_PATH) as conn:
            conn.execute("DELETE FROM messages WHERE session_id = ?", (self.session_id,))
            conn.execute("DELETE FROM summaries WHERE session_id = ?", (self.session_id,))
            conn.commit()
        logger.info(f"Memory cleared for session: {self.session_id}")


def get_memory(llm, session_id: str = "default") -> PersistentSummaryMemory:
    return PersistentSummaryMemory(llm=llm, session_id=session_id)