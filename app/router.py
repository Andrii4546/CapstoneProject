"""Intent router: classify query into RAG, LOCAL_LLM, or LINKEDIN."""
from langchain_openai import ChatOpenAI

from app.prompts import INTENT_ROUTER_PROMPT


def get_router_llm():
    return ChatOpenAI(model="gpt-4o-mini", temperature=0)


def route_intent(query: str) -> str:
    """Returns one of: RAG, LOCAL_LLM, LINKEDIN."""
    chain = INTENT_ROUTER_PROMPT | get_router_llm()
    response = chain.invoke({"query": query})
    text = (response.content or "").strip().upper()
    if "RAG" in text:
        intent = "RAG"
    elif "LINKEDIN" in text:
        intent = "LINKEDIN"
    else:
        intent = "LOCAL_LLM"
    print(f"Router: question={query[:200]!r} -> chosen_node={intent}")
    return intent
