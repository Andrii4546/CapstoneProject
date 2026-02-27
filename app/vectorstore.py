"""ChromaDB vector stores: main RAG collection and semantic cache collection."""
from pathlib import Path

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_openai import OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

from app.config import (
    CHROMA_PERSIST_DIR,
    CACHE_COLLECTION_NAME,
    OPENAI_EMBEDDING_MODEL,
    RAG_COLLECTION_NAME,
)

def get_embeddings() -> OpenAIEmbeddings:
    return OpenAIEmbeddings(model=OPENAI_EMBEDDING_MODEL)


def get_rag_vectorstore(create_if_missing: bool = True) -> Chroma:
    """Get or create the main RAG Chroma collection."""
    CHROMA_PERSIST_DIR.mkdir(parents=True, exist_ok=True)
    return Chroma(
        collection_name=RAG_COLLECTION_NAME,
        embedding_function=get_embeddings(),
        persist_directory=str(CHROMA_PERSIST_DIR),
    )


def get_cache_vectorstore(create_if_missing: bool = True) -> Chroma:
    """Get or create the semantic cache Chroma collection."""
    CHROMA_PERSIST_DIR.mkdir(parents=True, exist_ok=True)
    return Chroma(
        collection_name=CACHE_COLLECTION_NAME,
        embedding_function=get_embeddings(),
        persist_directory=str(CHROMA_PERSIST_DIR),
    )


def build_rag_from_documents(documents: list[Document], chunk_size: int = 1000, chunk_overlap: int = 200) -> Chroma:
    """Split documents and add to RAG Chroma collection."""
    if not documents:
        return get_rag_vectorstore()
    splitter = RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    chunks = splitter.split_documents(documents)
    vs = get_rag_vectorstore()
    vs.add_documents(chunks)
    return vs
