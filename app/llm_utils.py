"""LLM factory: returns ChatOpenAI or ChatOllama based on model name."""
from __future__ import annotations

from app.config import CHAT_MODEL_OPTIONS, LOCAL_LLM_BASE_URL


def is_ollama_model(model_name: str) -> bool:
    """Check if model is an Ollama model (vs OpenAI)."""
    return "llama" in model_name.lower()


def get_chat_llm(model_name: str, temperature: float = 0):
    """Return ChatOpenAI or ChatOllama based on model name."""
    if is_ollama_model(model_name):
        from langchain_community.chat_models import ChatOllama
        return ChatOllama(base_url=LOCAL_LLM_BASE_URL, model=model_name, temperature=temperature)
    from langchain_openai import ChatOpenAI
    return ChatOpenAI(model=model_name, temperature=temperature)
