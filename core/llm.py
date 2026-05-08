from langchain_groq import ChatGroq
from langchain_mistralai import ChatMistralAI
from config import GROQ_MODEL, MISTRAL_MODEL


def get_llm():
    """
    Primary LLM: Groq llama-3.1-8b-instant (free, fast).
    Falls back to Mistral if Groq fails.
    """
    try:
        return ChatGroq(model=GROQ_MODEL, temperature=0.3)
    except Exception as e:
        print(f"[WARN] Groq init failed: {e}. Falling back to Mistral.")
        return ChatMistralAI(model=MISTRAL_MODEL, temperature=0.3)