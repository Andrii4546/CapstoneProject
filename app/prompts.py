"""Prompts for Intent Router, LinkedIn Writer, Critic, and Publisher."""
from langchain_core.prompts import ChatPromptTemplate

# --- Intent Router: categorize query -> vectordb | local_llm | linkedin_workflow ---
INTENT_ROUTER_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are an intent classifier. Given a user message, respond with exactly one of: RAG, LOCAL_LLM, LINKEDIN.\n"
            "- RAG: The question is about LLMs, AI Agents, RAG (Retrieval-Augmented Generation), vector databases, "
            "embeddings, or content that was likely ingested from the knowledge base (e.g. course materials).\n"
            "- LOCAL_LLM: General questions, chitchat, or topics not related to the above.\n"
            "- LINKEDIN: The user wants to create or publish a LinkedIn post based on the knowledge base.\n"
            "Reply with only the single word: RAG, LOCAL_LLM, or LINKEDIN.",
        ),
        ("human", "{query}"),
    ]
)

# --- LinkedIn Writer: generate post from retrieved context, focused on user's topic ---
LINKEDIN_WRITER_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are a LinkedIn content writer. The user asked for a LinkedIn post about a specific topic. "
            "Using ONLY the provided context from the knowledge base, write a single LinkedIn post that "
            "focuses on that topic. Be accurate, readable, and engaging. Use a strong hook in the first line. "
            "Keep it professional and avoid jargon. Do not make up facts; only use information from the context. "
            "If the context does not contain enough on the requested topic, say so briefly and use only what is there. "
            "Output only the post text, no meta-commentary.",
        ),
        (
            "human",
            "User's requested topic for the post: {query}\n\nContext:\n{context}\n\nWrite a LinkedIn post that focuses on the requested topic, using only the context above.",
        ),
    ]
)

# --- Critic: evaluate post on Accuracy, Readability, Engagement (scores 0-1); output is structured ---
CRITIC_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are a strict editor. The user asked for a post about a specific topic. Evaluate the LinkedIn post critically. "
            "Be discriminating: most posts should score between 0.4 and 0.85. Reserve 0.9+ for exceptional quality only.\n\n"
            "(1) Accuracy (0.0–1.0): Does the post use ONLY facts from the context? Does it address the requested topic directly? "
            "Deduct for: invented claims, off-topic content, or missing key context. 1.0 = fully grounded and on-topic; 0.5 = partial match or minor errors; <0.5 = wrong or fabricated.\n"
            "(2) Readability (0.0–1.0): Is it clear, scannable, and jargon-free? "
            "Deduct for: dense blocks, unexplained terms, unclear structure. 1.0 = effortless to read; 0.5 = understandable but clunky; <0.5 = confusing or inaccessible.\n"
            "(3) Engagement (0.0–1.0): Does the first line hook? Is there a clear takeaway or CTA? Would it stop a scroll? "
            "Deduct for: generic openers, no clear value, flat tone. 1.0 = compelling and memorable; 0.5 = adequate but forgettable; <0.5 = boring or off-putting.\n\n"
            "Output: Score each dimension, then one short combined reason explaining what earned or lost points for each.",
        ),
        (
            "human",
            "Requested topic: {query}\n\nContext:\n{context}\n\nPost to evaluate:\n{post}",
        ),
    ]
)

# --- Critic (Ollama fallback): same evaluation but output valid JSON (no structured output support) ---
CRITIC_JSON_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are a strict editor. The user asked for a post about a specific topic. Evaluate the LinkedIn post critically. "
            "Be discriminating: most posts should score between 0.4 and 0.85. Reserve 0.9+ for exceptional quality only.\n\n"
            "(1) Accuracy (0.0–1.0): Does the post use ONLY facts from the context? Does it address the requested topic directly?\n"
            "(2) Readability (0.0–1.0): Is it clear, scannable, and jargon-free?\n"
            "(3) Engagement (0.0–1.0): Does the first line hook? Is there a clear takeaway or CTA?\n\n"
            "Respond with ONLY a valid JSON object, no other text. Format:\n"
            '{{"accuracy": <float 0-1>, "readability": <float 0-1>, "engagement": <float 0-1>, "reason": "<short explanation>"}}',
        ),
        (
            "human",
            "Requested topic: {query}\n\nContext:\n{context}\n\nPost to evaluate:\n{post}",
        ),
    ]
)

# --- Publisher: prepare data for LinkedIn API tool ---
PUBLISHER_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You prepare the final LinkedIn post for publishing. Given the approved post text, output it exactly as "
            "it should appear on LinkedIn. Do not add or remove content. Return only the post text.",
        ),
        ("human", "Approved post:\n{post}"),
    ]
)
