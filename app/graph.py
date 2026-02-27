"""Main LangGraph: semantic cache -> router -> RAG / local_llm / linkedin workflow."""
from __future__ import annotations

from typing import Annotated, Literal, TypedDict

from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langchain_core.messages import BaseMessage
from langchain_core.runnables import RunnableConfig

from app.config import (
    CRITIC_APPROVAL_THRESHOLD,
    CRITIC_MAX_ITERATIONS,
    LOCAL_LLM_BASE_URL,
    LOCAL_LLM_MODEL,
)
from app.vectorstore import get_rag_vectorstore
from app.router import route_intent
from app.semantic_cache import semantic_cache_get, semantic_cache_set
from app.agents import generate_linkedin_post, evaluate_post
from app.tools import publish_to_linkedin
from app.token_tracking import PrintCallbackHandler, TokenTrackingHandler
import warnings

warnings.filterwarnings(
    "ignore",
    message=".*parsed.*serialized value may not be as expected.*",
    category=UserWarning,
)

class GraphState(TypedDict, total=False):
    query: str
    intent: str  # CACHE_HIT, RAG, LOCAL_LLM, LINKEDIN
    answer: str
    context: str
    linkedin_post: str
    critic_scores: dict
    linkedin_iteration: int  # for Writer→Critic loop cap
    linkedin_candidates: list[dict]  # [{post, scores}, ...] for picking best when max iter reached
    publish_result: dict
    messages: Annotated[list[BaseMessage], add_messages]
    execution_trace: list[dict]  # [{node, detail}, ...] for UI
    chat_model: str  # Model for RAG, Writer, Critic (e.g. gpt-4o-mini, llama3.1:8b)


def _trace(state: GraphState, node: str, detail: dict) -> list[dict]:
    """Append a trace entry and return updated list."""
    trace = list(state.get("execution_trace") or [])
    trace.append({"node": node, "detail": detail})
    return trace


def _route_first(state: GraphState, config: RunnableConfig) -> GraphState:
    """Route intent first. LINKEDIN skips cache; RAG and LOCAL_LLM go to check_cache."""
    query = state["query"]
    intent = route_intent(query)
    trace = _trace(state, "router", {"intent": intent})
    return {**state, "intent": intent, "execution_trace": trace}


def _check_cache(state: GraphState, config: RunnableConfig) -> GraphState:
    """Check semantic cache for RAG and LOCAL_LLM; set intent to CACHE_HIT and answer if hit."""
    query = state["query"]
    cache = semantic_cache_get(query)
    if cache.hit and cache.answer:
        print(f"Router: question={query[:200]!r} -> chosen_node=CACHE_HIT")
        trace = _trace(state, "check_cache", {"chosen": "CACHE_HIT", "cache_hit": True})
        return {
            **state,
            "intent": "CACHE_HIT",
            "answer": cache.answer,
            "execution_trace": trace,
        }
    trace = _trace(state, "check_cache", {"chosen": state["intent"], "cache_hit": False})
    return {**state, "execution_trace": trace}


def _answer_rag(state: GraphState, config: RunnableConfig) -> GraphState:
    """Retrieve from RAG vectorstore and answer with selected chat model."""
    from langchain_core.prompts import ChatPromptTemplate

    from app.config import OPENAI_CHAT_MODEL
    from app.llm_utils import get_chat_llm

    vs = get_rag_vectorstore()
    docs = vs.similarity_search(state["query"], k=5)
    context = "\n\n".join(d.page_content for d in docs)
    prompt = ChatPromptTemplate.from_messages([
        ("system", "Answer the question using only the following context. If the context does not contain the answer, say so."),
        ("human", "Context:\n{context}\n\nQuestion: {query}"),
    ])
    chat_model = state.get("chat_model") or OPENAI_CHAT_MODEL
    llm = get_chat_llm(chat_model, temperature=0)
    chain = prompt | llm
    response = chain.invoke({"context": context, "query": state["query"]}, config=config)
    answer = (response.content or "").strip()
    semantic_cache_set(state["query"], answer)
    trace = _trace(
        state, "rag",
        {"doc_count": len(docs), "context_preview": (context[:300] + "…") if len(context) > 300 else context},
    )
    return {**state, "answer": answer, "context": context, "execution_trace": trace}


def _answer_local_llm(state: GraphState, config: RunnableConfig) -> GraphState:
    """Answer with local Ollama (general questions)."""
    from langchain_core.prompts import ChatPromptTemplate
    from langchain_community.chat_models import ChatOllama

    llm = ChatOllama(base_url=LOCAL_LLM_BASE_URL, model=LOCAL_LLM_MODEL, temperature=0.5)
    prompt = ChatPromptTemplate.from_messages([
        ("system", "You are a helpful assistant. Answer concisely."),
        ("human", "{query}"),
    ])
    chain = prompt | llm
    response = chain.invoke({"query": state["query"]}, config=config)
    answer = (response.content or "").strip()
    semantic_cache_set(state["query"], answer)
    trace = _trace(state, "local_llm", {"answer_preview": (answer[:200] + "…") if len(answer) > 200 else answer})
    return {**state, "answer": answer, "execution_trace": trace}


def _linkedin_setup(state: GraphState, config: RunnableConfig) -> GraphState:
    """Retrieve context from RAG for LinkedIn post; start Writer→Critic loop."""
    vs = get_rag_vectorstore()
    search_query = state["query"] or "LLM AI RAG agents"
    docs = vs.similarity_search(search_query, k=8)
    context = "\n\n".join(d.page_content for d in docs)
    trace = _trace(
        state, "linkedin_setup",
        {"search_query": search_query[:100], "doc_count": len(docs), "context_preview": (context[:400] + "…") if len(context) > 400 else context},
    )
    return {**state, "context": context, "linkedin_iteration": 0, "linkedin_candidates": [], "execution_trace": trace}


def _linkedin_writer(state: GraphState, config: RunnableConfig) -> GraphState:
    """Writer node: generate LinkedIn post from context, focused on the user's query."""
    context = state.get("context") or ""
    query = state.get("query") or ""
    chat_model = state.get("chat_model")
    post = generate_linkedin_post(context, query=query, config=config, chat_model=chat_model)
    iteration = (state.get("linkedin_iteration") or 0) + 1
    print(f"Router: linkedin_writer iteration={iteration}")
    trace = _trace(
        state, "linkedin_writer",
        {"iteration": iteration, "post_preview": (post[:350] + "…") if len(post) > 350 else post},
    )
    return {**state, "linkedin_post": post, "linkedin_iteration": iteration, "execution_trace": trace}


def _score_avg(scores: dict) -> float:
    """Average of accuracy, readability, engagement. Used to pick best post when max iter reached."""
    keys = ("accuracy", "readability", "engagement")
    return sum(scores.get(k, 0) for k in keys) / len(keys)


def _linkedin_critic(state: GraphState, config: RunnableConfig) -> GraphState:
    """Critic node: evaluate post; set critic_scores and answer. When max iter reached without approval, pick best candidate."""
    context = state.get("context") or ""
    post = state.get("linkedin_post") or ""
    query = state.get("query") or ""
    chat_model = state.get("chat_model")
    scores = evaluate_post(context, post, query=query, config=config, chat_model=chat_model)
    s = scores
    iteration = state.get("linkedin_iteration") or 0
    approved = all(s.get(k, 0) >= CRITIC_APPROVAL_THRESHOLD for k in ("accuracy", "readability", "engagement"))
    next_step = "linkedin_end" if approved or iteration >= CRITIC_MAX_ITERATIONS else "linkedin_writer"

    candidates = list(state.get("linkedin_candidates") or [])
    candidates.append({"post": post, "scores": dict(s)})

    # When max iter reached without approval: pick best post by average score
    if iteration >= CRITIC_MAX_ITERATIONS and not approved and candidates:
        best = max(candidates, key=lambda c: _score_avg(c["scores"]))
        post = best["post"]
        scores = best["scores"]
        s = scores

    answer = f"Generated LinkedIn post (Accuracy: {s.get('accuracy', 0):.2f}, Readability: {s.get('readability', 0):.2f}, Engagement: {s.get('engagement', 0):.2f}):\n\n{post}"
    trace = _trace(
        state, "linkedin_critic",
        {
            "iteration": iteration,
            "scores": dict(s),
            "reason": s.get("reason", ""),
            "post": post,
            "approved": approved,
            "next": next_step,
        },
    )
    return {
        **state,
        "linkedin_post": post,
        "critic_scores": scores,
        "answer": answer,
        "linkedin_candidates": candidates,
        "execution_trace": trace,
    }


def _linkedin_after_critic(state: GraphState) -> Literal["linkedin_writer", "linkedin_end"]:
    """Conditional: loop back to writer or end (approved or max iterations)."""
    scores = state.get("critic_scores") or {}
    threshold = CRITIC_APPROVAL_THRESHOLD
    iteration = state.get("linkedin_iteration") or 0
    approved = all(
        scores.get(k, 0) >= threshold for k in ("accuracy", "readability", "engagement")
    )
    if approved or iteration >= CRITIC_MAX_ITERATIONS:
        print(f"Router: linkedin_critic -> END (approved={approved}, iteration={iteration})")
        return "linkedin_end"
    print(f"Router: linkedin_critic -> linkedin_writer (regenerate, iteration={iteration})")
    return "linkedin_writer"


def _route_from_start(state: GraphState) -> Literal["check_cache", "linkedin_setup"]:
    """LINKEDIN skips cache; RAG and LOCAL_LLM go through check_cache."""
    if state["intent"] == "LINKEDIN":
        return "linkedin_setup"
    return "check_cache"


def _route_after_cache(state: GraphState) -> Literal["rag", "local_llm", "__end__"]:
    if state["intent"] == "CACHE_HIT":
        return "__end__"
    if state["intent"] == "RAG":
        return "rag"
    return "local_llm"


def build_graph() -> StateGraph:
    """Build the main agent graph. LinkedIn path uses Writer→Critic with conditional edge (no Python for-loop)."""
    graph = StateGraph(GraphState)

    graph.add_node("router", _route_first)
    graph.add_node("check_cache", _check_cache)
    graph.add_node("rag", _answer_rag)
    graph.add_node("local_llm", _answer_local_llm)
    graph.add_node("linkedin_setup", _linkedin_setup)
    graph.add_node("linkedin_writer", _linkedin_writer)
    graph.add_node("linkedin_critic", _linkedin_critic)

    graph.add_edge(START, "router")
    graph.add_conditional_edges("router", _route_from_start, {
        "check_cache": "check_cache",
        "linkedin_setup": "linkedin_setup",
    })
    graph.add_conditional_edges("check_cache", _route_after_cache, {
        "__end__": END,
        "rag": "rag",
        "local_llm": "local_llm",
    })
    graph.add_edge("rag", END)
    graph.add_edge("local_llm", END)
    graph.add_edge("linkedin_setup", "linkedin_writer")
    graph.add_edge("linkedin_writer", "linkedin_critic")
    graph.add_conditional_edges("linkedin_critic", _linkedin_after_critic, {
        "linkedin_writer": "linkedin_writer",
        "linkedin_end": END,
    })

    
    return graph


def run_query(
    query: str,
    session_id: str | None = None,
    publish_linkedin: bool = False,
    chat_model: str | None = None,
) -> dict:
    """
    Run the full pipeline: cache -> router -> RAG/local/LinkedIn.
    If publish_linkedin is True and intent was LINKEDIN, also run publish node.
    Returns state dict with answer, linkedin_post, critic_scores, publish_result, token usage.
    """
    from app.config import OPENAI_CHAT_MODEL

    token_handler = TokenTrackingHandler()
    initial: GraphState = {
        "query": query,
        "intent": "",
        "answer": "",
        "context": "",
        "linkedin_post": "",
        "critic_scores": {},
        "publish_result": {},
        "messages": [],
        "execution_trace": [],
        "chat_model": chat_model or OPENAI_CHAT_MODEL,
    }
    workflow = build_graph().compile()
    config = {"callbacks": [token_handler]}
    result = workflow.invoke(initial, config=config)

    if publish_linkedin and result.get("linkedin_post"):
        result["publish_result"] = publish_to_linkedin(
            result["linkedin_post"],
            chat_model=result.get("chat_model") or chat_model,
        )

    result["token_usage"] = {
        "prompt_tokens": token_handler.prompt_tokens,
        "completion_tokens": token_handler.completion_tokens,
        "total_tokens": token_handler.total_tokens,
    }
    return result

if __name__ == "__main__":
    result = run_query("Generate linkedin post about What is Agentic AI system?")
    print(result)
