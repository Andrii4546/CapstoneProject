"""Configuration loaded from environment."""
import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

# OpenAI (embeddings + RAG/Writer/Critic/Router)
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")
OPENAI_EMBEDDING_MODEL = os.getenv("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small")
OPENAI_CHAT_MODEL = os.getenv("OPENAI_CHAT_MODEL", "gpt-4o-mini")

# Local LLM for non-RAG questions (Ollama)
LOCAL_LLM_BASE_URL = os.getenv("LOCAL_LLM_BASE_URL", "http://localhost:11434")
LOCAL_LLM_MODEL = os.getenv("LOCAL_LLM_MODEL", "llama3.1:8b")

# Paths
DATA_DIR = Path(os.getenv("DATA_DIR", "data")).resolve()
CHROMA_PERSIST_DIR = Path(os.getenv("CHROMA_PERSIST_DIR", "chroma_db")).resolve()
STATE_MEMORY_DIR = Path(os.getenv("STATE_MEMORY_DIR", "state_memory")).resolve()

# Semantic cache
CACHE_DISTANCE_THRESHOLD = float(os.getenv("CACHE_DISTANCE_THRESHOLD", "0.1"))

# Critic
CRITIC_MODEL = os.getenv("CRITIC_MODEL", "chatgpt-4o-mini")
CRITIC_APPROVAL_THRESHOLD = float(os.getenv("CRITIC_APPROVAL_THRESHOLD", "0.8"))
CRITIC_MAX_ITERATIONS = int(os.getenv("CRITIC_MAX_ITERATIONS", "3"))

# LinkedIn
LINKEDIN_USE_SANDBOX = os.getenv("LINKEDIN_USE_SANDBOX", "true").lower() in ("true", "1", "yes")
LINKEDIN_ACCESS_TOKEN = os.getenv("LINKEDIN_ACCESS_TOKEN", "")
LINKEDIN_PROFILE_ID = os.getenv("LINKEDIN_PROFILE_ID", "")

# RAG
RAG_COLLECTION_NAME = "rag_documents"
CACHE_COLLECTION_NAME = "semantic_cache"

# Chat model options for UI dropdown (display_label -> api_model_name)
# For Ollama models, api_model_name is used with ChatOllama
CHAT_MODEL_OPTIONS = [
    ("ChatGPT-4", "gpt-4"),
    ("chatgpt-4o-mini", "gpt-4o-mini"),
    ("ollama3.1:8b", "llama3.1:8b"),  # Ollama model
]
