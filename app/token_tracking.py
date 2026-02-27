"""Token usage tracking and debug callbacks."""
from __future__ import annotations

from typing import Any
from uuid import UUID

from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.outputs import LLMResult


def _is_openai_api_llm(serialized: dict[str, Any]) -> bool:
    """True if this LLM is OpenAI API (ChatOpenAI), not e.g. Ollama."""
    id_ = serialized.get("id")
    if isinstance(id_, list):
        return "langchain_openai" in id_ or "ChatOpenAI" in [str(x) for x in id_]
    return "openai" in str(id_).lower() if id_ else False


class PrintCallbackHandler(BaseCallbackHandler):
    """Prints when LLM and chain calls start/end (for debugging)."""

    def on_llm_start(self, serialized: dict[str, Any], prompts: list[str], **kwargs: Any) -> None:
        preview = (prompts[0][:80] + "...") if prompts and len(prompts[0]) > 80 else (prompts[0] if prompts else "")
        print(f"[callback] LLM start: prompt preview={preview!r}")

    def on_llm_end(self, response: LLMResult, **kwargs: Any) -> None:
        n = sum(len(g) for g in (response.generations or []))
        print(f"[callback] LLM end: {n} generation(s)")

    def on_chain_start(self, serialized: dict[str, Any] | None, inputs: dict[str, Any] | None, **kwargs: Any) -> None:
        serialized = serialized or {}
        id_ = serialized.get("id")
        name = id_[-1] if isinstance(id_, list) and id_ else (id_ or "chain")
        print(f"[callback] Chain start: {name}")

    def on_chain_end(self, outputs: Any, **kwargs: Any) -> None:
        print("[callback] Chain end")


class TokenTrackingHandler(BaseCallbackHandler):
    """Accumulates prompt/completion token counts from OpenAI API LLM calls only (excludes e.g. Ollama)."""

    def __init__(self) -> None:
        self.prompt_tokens = 0
        self.completion_tokens = 0
        self._openai_run_ids: set[UUID] = set()

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens

    def on_llm_start(self, serialized: dict[str, Any], prompts: list[str], **kwargs: Any) -> None:
        if _is_openai_api_llm(serialized):
            run_id = kwargs.get("run_id")
            if run_id is not None:
                self._openai_run_ids.add(run_id)

    def on_llm_end(self, response: LLMResult, **kwargs: Any) -> None:
        run_id = kwargs.get("run_id")
        if run_id is None or run_id not in self._openai_run_ids:
            return
        self._openai_run_ids.discard(run_id)
        for gen_list in (response.generations or []):
            for gen in gen_list:
                if gen.message.response_metadata:
                    usage = gen.message.response_metadata.get("usage", {}) or gen.message.response_metadata.get(
                        "token_usage", {}
                    )
                    self.prompt_tokens += int(usage.get("input_tokens", 0) or usage.get("prompt_tokens", 0))
                    self.completion_tokens += int(usage.get("output_tokens", 0) or usage.get("completion_tokens", 0))

    def reset(self) -> None:
        self.prompt_tokens = 0
        self.completion_tokens = 0
        self._openai_run_ids.clear()
