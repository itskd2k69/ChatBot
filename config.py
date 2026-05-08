# ============================================================
# Central Configuration — change anything here only
# ============================================================

CHROMA_DIR = "chroma_db"

# Chunking
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200

# Retriever
MMR_K = 4
MMR_FETCH_K = 10
MMR_LAMBDA = 0.5

# Memory
MEMORY_WINDOW = 6           # Last 6 raw messages always fed to LLM
SUMMARY_THRESHOLD = 10      # Summarize every 10 messages

# Web Search
WEB_SEARCH_RESULTS = 3

# Models
GROQ_MODEL = "llama-3.1-8b-instant"
MISTRAL_MODEL = "mistral-small-2506"
EMBEDDING_MODEL = "embed-english-v3.0"