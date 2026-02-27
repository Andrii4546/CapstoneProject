"""Streamlit UI: ingestion, Q&A, LinkedIn post creation and publish, token usage, state memory."""
from __future__ import annotations

import warnings

import streamlit as st

# Suppress Pydantic serializer warning when LangChain structured output (e.g. CriticScores)
# is serialized — "parsed" field expects None but holds the structured instance.
warnings.filterwarnings(
    "ignore",
    message=".*parsed.*serialized value may not be as expected.*",
    category=UserWarning,
)

from app.config import CHAT_MODEL_OPTIONS, DATA_DIR
from app.ingestion import ingest_directory
from app.semantic_cache import semantic_cache_clear
from app.vectorstore import build_rag_from_documents
from app.graph import run_query
from app.state_memory import load_state, save_state
from app.tools import publish_to_linkedin


def _render_trace_step(step: dict, step_index: int) -> None:
    """Render a single execution trace step (node + detail) for the UI."""
    node = step.get("node", "?")
    detail = step.get("detail") or {}
    node_label = node.replace("_", " ").title()
    if node == "router":
        st.markdown(f"**Intent:** `{detail.get('intent', '?')}`")
    elif node == "check_cache":
        st.markdown(f"**Chosen path:** `{detail.get('chosen', '?')}` (cache hit: {detail.get('cache_hit', False)})")
    elif node == "rag":
        st.markdown(f"**Retrieved:** {detail.get('doc_count', 0)} chunks")
        if detail.get("context_preview"):
            with st.expander("Context preview"):
                st.text(detail["context_preview"])
    elif node == "local_llm":
        if detail.get("answer_preview"):
            with st.expander("Answer preview"):
                st.text(detail["answer_preview"])
    elif node == "linkedin_setup":
        st.markdown(f"**Search query:** {detail.get('search_query', '')}")
        st.markdown(f"**Retrieved:** {detail.get('doc_count', 0)} docs for context")
        if detail.get("context_preview"):
            with st.expander("Context preview"):
                st.text(detail["context_preview"])
    elif node == "linkedin_writer":
        st.markdown(f"**Iteration:** {detail.get('iteration', '?')}")
        if detail.get("post_preview"):
            with st.expander("Generated post preview"):
                st.text(detail["post_preview"])
    elif node == "linkedin_critic":
        st.markdown(f"**Iteration:** {detail.get('iteration', '?')}")
        scores = detail.get("scores") or {}
        if scores:
            col_a, col_b, col_c = st.columns(3)
            col_a.metric("Accuracy", f"{scores.get('accuracy', 0):.2f}")
            col_b.metric("Readability", f"{scores.get('readability', 0):.2f}")
            col_c.metric("Engagement", f"{scores.get('engagement', 0):.2f}")
        if detail.get("reason"):
            st.caption(f"Reason: {detail['reason']}")
        st.markdown(f"**Approved:** {detail.get('approved', False)} → next: `{detail.get('next', '?')}`")
        post_text = detail.get("post") or detail.get("post_preview")
        if post_text:
            with st.expander("Post evaluated"):
                st.text(post_text)
    else:
        st.json(detail)


def init_session_state():
    if "session_id" not in st.session_state:
        st.session_state.session_id = "default"
    if "history" not in st.session_state:
        st.session_state.history = []
    if "token_usage" not in st.session_state:
        st.session_state.token_usage = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}


def main():
    init_session_state()
    st.set_page_config(page_title="Capstone: RAG & LinkedIn Agent", layout="wide")
    st.title("Capstone: RAG, Agents & LinkedIn Post")

    with st.sidebar:
        st.subheader("Chat model")
        chat_model_options = [opt[0] for opt in CHAT_MODEL_OPTIONS]
        chat_model_labels = {opt[0]: opt[1] for opt in CHAT_MODEL_OPTIONS}
        chat_model_label = st.selectbox(
            "ChatModel",
            options=chat_model_options,
            index=1,
            key="chat_model_select",
        )
        chat_model_api = chat_model_labels.get(chat_model_label, "gpt-4o-mini")

        st.divider()
        st.subheader("Data ingestion")
        data_dir = st.text_input("Data directory (PDF + MP4)", value=str(DATA_DIR))
        if st.button("Ingest & build RAG"):
            with st.spinner("Ingesting..."):
                from pathlib import Path
                docs = ingest_directory(Path(data_dir))
                if docs:
                    build_rag_from_documents(docs)
                    st.success(f"Ingested {len(docs)} document(s). RAG index updated.")
                else:
                    st.warning("No PDF/MP4 files found or directory empty.")

        st.divider()
        st.subheader("Semantic cache")
        if st.button("Clear cached answers"):
            try:
                semantic_cache_clear()
                st.success("Semantic cache cleared.")
            except Exception as e:
                st.error(str(e))

        st.divider()
        st.subheader("Session")
        st.session_state.session_id = st.text_input("Session ID", value=st.session_state.session_id)
        if st.button("Load state"):
            state = load_state(st.session_state.session_id)
            if state:
                st.session_state.history = state.get("history", [])
                st.session_state.token_usage = state.get("token_usage", st.session_state.token_usage)
                st.success("State loaded.")
            else:
                st.info("No saved state for this session.")
        if st.button("Save state"):
            save_state(
                st.session_state.session_id,
                {"history": st.session_state.history, "token_usage": st.session_state.token_usage},
            )
            st.success("State saved.")

        st.divider()
        st.subheader("Token usage (OpenAI API)")
        u = st.session_state.token_usage
        st.metric("Prompt tokens", u["prompt_tokens"])
        st.metric("Completion tokens", u["completion_tokens"])
        st.metric("Total tokens", u["total_tokens"])

    tab_q, tab_linkedin = st.tabs(["Q&A", "LinkedIn post"])

    with tab_q:
        st.subheader("Ask a question")
        query = st.text_area("Query", height=100, placeholder="e.g. What is RAG? or Create a LinkedIn post about AI agents.")
        run_btn = st.button("Run")

        if run_btn and query:
            with st.spinner("Thinking..."):
                try:
                    result = run_query(query, session_id=st.session_state.session_id, publish_linkedin=False, chat_model=chat_model_api)
                    answer = result.get("answer", "")
                    intent = result.get("intent", "")
                    st.session_state.history.append({
                        "query": query,
                        "answer": answer,
                        "intent": intent,
                        "linkedin_post": result.get("linkedin_post"),
                        "critic_scores": result.get("critic_scores"),
                        "publish_result": None,
                        "discarded": False,
                        "execution_trace": result.get("execution_trace") or [],
                    })
                    prev = st.session_state.token_usage
                    usage = result.get("token_usage", {})
                    st.session_state.token_usage = {
                        "prompt_tokens": prev["prompt_tokens"] + usage.get("prompt_tokens", 0),
                        "completion_tokens": prev["completion_tokens"] + usage.get("completion_tokens", 0),
                        "total_tokens": prev["total_tokens"] + usage.get("total_tokens", 0),
                    }
                except Exception as e:
                    st.error(str(e))

        # Show last response (including generated LinkedIn post with Publish/Discard)
        if st.session_state.history:
            last = st.session_state.history[-1]
            st.write("**Intent:** ", last.get("intent", ""))
            st.write("**Answer:**")
            st.write(last.get("answer", ""))

            # Collapsible execution trace (reasoning / graph steps)
            trace = last.get("execution_trace") or []
            if trace:
                with st.expander("Execution trace (reasoning)", expanded=False):
                    for i, step in enumerate(trace):
                        node = step.get("node", "?")
                        node_label = node.replace("_", " ").title()
                        with st.expander(f"Step {i + 1}: {node_label}", expanded=(node == "linkedin_critic")):
                            _render_trace_step(step, i)

            if last.get("linkedin_post"):
                st.write("**Generated post:**")
                st.text_area("Post", value=last["linkedin_post"], height=200, disabled=True, key="qa_post")
                if last.get("critic_scores"):
                    st.write("**Scores:**", last["critic_scores"])
                if not last.get("publish_result") and not last.get("discarded"):
                    st.caption("Publish this post to LinkedIn or discard it.")
                    col_pub, col_dis = st.columns(2)
                    with col_pub:
                        if st.button("Publish", key="qa_publish"):
                            try:
                                res = publish_to_linkedin(last["linkedin_post"], chat_model=chat_model_api)
                                last["publish_result"] = res
                                st.rerun()
                            except Exception as e:
                                st.error(str(e))
                    with col_dis:
                        if st.button("Discard", key="qa_discard"):
                            last["discarded"] = True
                            st.rerun()
                elif last.get("publish_result"):
                    st.success("Published to LinkedIn.")
                    st.json(last["publish_result"])
                elif last.get("discarded"):
                    st.info("Post discarded.")

        if st.session_state.history:
            st.divider()
            st.subheader("History")
            for i, h in enumerate(reversed(st.session_state.history[-10:])):
                with st.expander(f"Q: {h['query'][:50]}..."):
                    st.write("Intent:", h.get("intent"))
                    st.write(h.get("answer", ""))

    with tab_linkedin:
        st.subheader("LinkedIn workflow")
        st.info("Use the Q&A tab and ask e.g. 'Create a LinkedIn post about RAG' to generate a post, or generate one here. Then choose Publish or Discard.")
        if "linkedin_tab_post" not in st.session_state:
            st.session_state.linkedin_tab_post = None
        if "linkedin_tab_scores" not in st.session_state:
            st.session_state.linkedin_tab_scores = None
        if "linkedin_tab_published" not in st.session_state:
            st.session_state.linkedin_tab_published = None
        if "linkedin_tab_discarded" not in st.session_state:
            st.session_state.linkedin_tab_discarded = False
        if "linkedin_tab_trace" not in st.session_state:
            st.session_state.linkedin_tab_trace = []

        linkedin_query = st.text_input("Topic (optional)", placeholder="e.g. AI agents and RAG")
        if st.button("Generate LinkedIn post", key="gen_li"):
            q = linkedin_query.strip() or "Create a LinkedIn post about LLM, AI agents and RAG from the knowledge base."
            st.session_state.linkedin_tab_discarded = False
            st.session_state.linkedin_tab_published = None
            with st.spinner("Generating and evaluating post..."):
                try:
                    result = run_query(q, session_id=st.session_state.session_id, publish_linkedin=False, chat_model=chat_model_api)
                    if result.get("linkedin_post"):
                        st.session_state.linkedin_tab_post = result["linkedin_post"]
                        st.session_state.linkedin_tab_scores = result.get("critic_scores")
                        st.session_state.linkedin_tab_trace = result.get("execution_trace") or []
                    else:
                        st.session_state.linkedin_tab_post = None
                        st.session_state.linkedin_tab_scores = None
                        st.session_state.linkedin_tab_trace = []
                        st.write(result.get("answer", "No post generated."))
                except Exception as e:
                    st.error(str(e))

        if st.session_state.linkedin_tab_post and not st.session_state.linkedin_tab_discarded:
            trace_li = st.session_state.linkedin_tab_trace or []
            if trace_li:
                with st.expander("Execution trace (reasoning)", expanded=False):
                    for i, step in enumerate(trace_li):
                        node = step.get("node", "?")
                        node_label = node.replace("_", " ").title()
                        with st.expander(f"Step {i + 1}: {node_label}", expanded=(node == "linkedin_critic")):
                            _render_trace_step(step, i)
            st.write("**Generated post:**")
            st.text_area("Post text", value=st.session_state.linkedin_tab_post, height=200, disabled=True, key="li_post")
            if st.session_state.linkedin_tab_scores:
                st.write("**Scores:**", st.session_state.linkedin_tab_scores)
            if st.session_state.linkedin_tab_published is None:
                st.caption("Publish this post to LinkedIn or discard it.")
                col_pub, col_dis = st.columns(2)
                with col_pub:
                    if st.button("Publish", key="li_publish"):
                        try:
                            res = publish_to_linkedin(st.session_state.linkedin_tab_post, chat_model=chat_model_api)
                            st.session_state.linkedin_tab_published = res
                            st.rerun()
                        except Exception as e:
                            st.error(str(e))
                with col_dis:
                    if st.button("Discard", key="li_discard"):
                        st.session_state.linkedin_tab_discarded = True
                        st.rerun()
            else:
                st.success("Published to LinkedIn.")
                st.json(st.session_state.linkedin_tab_published)
        elif st.session_state.linkedin_tab_discarded:
            st.info("Post discarded. Generate a new post above if you like.")


if __name__ == "__main__":
    main()
