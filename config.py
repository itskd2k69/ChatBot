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
MEMORY_WINDOW = 5  # Number of past conversation turns to keep

# Web Search
WEB_SEARCH_RESULTS = 3

# Models
GROQ_MODEL = "llama-3.1-8b-instant"
MISTRAL_MODEL = "mistral-small-2506"
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"