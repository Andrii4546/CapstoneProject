"""Writer and Critic agents for LinkedIn post generation and self-reflection."""
from __future__ import annotations

import json
import re
import warnings
from typing import Any

from pydantic import BaseModel, Field

from app.config import CRITIC_APPROVAL_THRESHOLD, CRITIC_MAX_ITERATIONS, CRITIC_MODEL, OPENAI_CHAT_MODEL
from app.llm_utils import is_ollama_model
from app.prompts import CRITIC_JSON_PROMPT, CRITIC_PROMPT, LINKEDIN_WRITER_PROMPT
from langchain_core.runnables import RunnableConfig


class CriticScores(BaseModel):
    """Structured output for the Critic agent."""

    accuracy: float = Field(description="Does the post reflect the context correctly? (0.0 to 1.0)")
    readability: float = Field(description="Is it free of jargon and easy to skim? (0.0 to 1.0)")
    engagement: float = Field(description="Is the hook strong enough? (0.0 to 1.0)")
    reason: str = Field(description="One short sentence explaining the scores.")


def get_writer_llm(chat_model: str | None = None):
    from app.llm_utils import get_chat_llm
    model = chat_model or OPENAI_CHAT_MODEL
    return get_chat_llm(model, temperature=0.7)


def get_critic_llm(chat_model: str | None = None):
    from app.llm_utils import get_chat_llm
    model = chat_model or CRITIC_MODEL
    return get_chat_llm(model, temperature=0)


def generate_linkedin_post(
    context: str,
    query: str = "",
    config: RunnableConfig | None = None,
    chat_model: str | None = None,
) -> str:
    """Writer agent: generate a LinkedIn post from context, focused on the user's requested topic (query)."""
    chain = LINKEDIN_WRITER_PROMPT | get_writer_llm(chat_model)
    response = chain.invoke(
        {"context": context, "query": query or "content from the knowledge base"},
        config=config or {},
    )
    return (response.content or "").strip()


def _parse_critic_json(response_text: str) -> dict[str, Any]:
    """Extract and parse JSON from Critic response (handles markdown code blocks)."""
    text = (response_text or "").strip()
    # Try to extract JSON from markdown code block if present
    match = re.search(r"```(?:json)?\s*(\{[\s\S]*?\})\s*```", text)
    if match:
        text = match.group(1)
    else:
        match = re.search(r"\{[\s\S]*\}", text)
        if match:
            text = match.group(0)
    data = json.loads(text)
    return {
        "accuracy": float(data.get("accuracy", 0)),
        "readability": float(data.get("readability", 0)),
        "engagement": float(data.get("engagement", 0)),
        "reason": str(data.get("reason", "")),
    }


def evaluate_post(
    context: str,
    post: str,
    query: str = "",
    config: RunnableConfig | None = None,
    chat_model: str | None = None,
) -> dict[str, Any]:
    """Critic agent: score post on accuracy (incl. topic relevance), readability, engagement (0-1)."""
    model = chat_model or CRITIC_MODEL
    invoke_kw = {"context": context, "post": post, "query": query or "content from the knowledge base"}
    cfg = config or {}

    if is_ollama_model(model):
        # Ollama doesn't support with_structured_output; use JSON prompt and parse
        chain = CRITIC_JSON_PROMPT | get_critic_llm(chat_model)
        response = chain.invoke(invoke_kw, config=cfg)
        text = response.content if hasattr(response, "content") else str(response)
        return _parse_critic_json(text)
    else:
        # OpenAI: use structured output
        structured_llm = get_critic_llm(chat_model).with_structured_output(CriticScores)
        chain = CRITIC_PROMPT | structured_llm
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore",
                message=".*parsed.*serialized value may not be as expected.*",
                category=UserWarning,
            )
            result: CriticScores = chain.invoke(invoke_kw, config=cfg)
        return {
            "accuracy": result.accuracy,
            "readability": result.readability,
            "engagement": result.engagement,
            "reason": result.reason,
        }


def run_writer_critic_loop(
    context: str,
    query: str = "",
    approval_threshold: float | None = None,
    max_iterations: int | None = None,
    config: RunnableConfig | None = None,
) -> tuple[str, dict[str, Any]]:
    """
    Generate post with Writer, evaluate with Critic; regenerate if below threshold until max_iterations.
    Returns (final_post, scores).

    Note: The main app uses the same logic as a LangGraph loop (writer → critic → conditional edge
    back to writer or END). This helper is kept for tests or use outside the graph.
    """
    threshold = approval_threshold if approval_threshold is not None else CRITIC_APPROVAL_THRESHOLD
    max_it = max_iterations if max_iterations is not None else CRITIC_MAX_ITERATIONS
    post = generate_linkedin_post(context, query=query or "", config=config)
    for _ in range(max_it - 1):
        scores = evaluate_post(context, post, query=query or "", config=config)
        if all(
            scores[k] >= threshold
            for k in ("accuracy", "readability", "engagement")
        ):
            return post, scores
        post = generate_linkedin_post(context, query=query or "", config=config)
    scores = evaluate_post(context, post, query=query or "", config=config)
    return post, scores
