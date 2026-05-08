from langchain_core.chat_history import InMemoryChatMessageHistory
from langchain_core.messages import BaseMessage
from config import MEMORY_WINDOW


class SlidingWindowMemory:
    """
    Pure langchain-core implementation.
    No dependency on langchain_classic or deprecated langchain.memory.
    Keeps last k human+AI turn pairs.
    """

    def __init__(self, k: int = MEMORY_WINDOW):
        self.k = k
        self._history = InMemoryChatMessageHistory()

    def load_memory_variables(self, _: dict) -> dict:
        messages = self._history.messages
        # Keep only last k*2 messages (k human + k AI)
        trimmed = messages[-(self.k * 2):]
        return {"chat_history": trimmed}

    def save_context(self, inputs: dict, outputs: dict):
        from langchain_core.messages import HumanMessage, AIMessage
        self._history.add_message(HumanMessage(content=inputs["input"]))
        self._history.add_message(AIMessage(content=outputs["output"]))

    def clear(self):
        self._history.clear()


def get_memory() -> SlidingWindowMemory:
    return SlidingWindowMemory(k=MEMORY_WINDOW)