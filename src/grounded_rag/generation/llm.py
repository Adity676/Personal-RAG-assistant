"""LiteLLM Router gateway: one interface, local Ollama primary + optional cloud fallback.

Switching providers is then a pure environment change (``PRIMARY_LLM`` /
``FALLBACK_LLM``). We also record which model actually answered, since a
fallback may have fired silently.
"""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any

from grounded_rag.config import Settings


def make_router(cfg: Settings) -> Any:
    """Build a LiteLLM Router named ``rag-llm`` (with ``rag-llm-backup`` if configured)."""
    from litellm import Router

    if cfg.primary_llm.startswith("ollama/"):
        primary_params: dict[str, Any] = {
            "model": cfg.primary_llm,
            "api_base": cfg.ollama_base_url,
        }
    else:
        primary_params = {"model": cfg.primary_llm}

    model_list: list[dict[str, Any]] = [{"model_name": "rag-llm", "litellm_params": primary_params}]
    kwargs: dict[str, Any] = {
        "model_list": model_list,
        "num_retries": 2,
        "timeout": cfg.llm_timeout_s,
    }
    if cfg.fallback_llm:
        model_list.append(
            {"model_name": "rag-llm-backup", "litellm_params": {"model": cfg.fallback_llm}}
        )
        kwargs["fallbacks"] = [{"rag-llm": ["rag-llm-backup"]}]

    return Router(**kwargs)


def _message_text(resp: Any) -> str:
    content = resp.choices[0].message.content
    return content if isinstance(content, str) else str(content or "")


def _provider_of(resp: Any) -> str:
    model = getattr(resp, "model", None)
    if model:
        return str(model)
    hidden = getattr(resp, "_hidden_params", {}) or {}
    return str(hidden.get("model", "unknown"))


def complete(
    router: Any,
    messages: list[dict[str, str]],
    temperature: float = 0.1,
    max_tokens: int | None = None,
) -> str:
    """One non-streaming completion; returns the answer text."""
    kwargs: dict[str, Any] = {"model": "rag-llm", "messages": messages, "temperature": temperature}
    if max_tokens:
        kwargs["max_tokens"] = max_tokens
    resp = router.completion(**kwargs)
    return _message_text(resp)


def complete_detailed(
    router: Any,
    messages: list[dict[str, str]],
    temperature: float = 0.1,
    max_tokens: int | None = None,
) -> tuple[str, str]:
    """Like :func:`complete` but also returns the model that actually answered."""
    kwargs: dict[str, Any] = {"model": "rag-llm", "messages": messages, "temperature": temperature}
    if max_tokens:
        kwargs["max_tokens"] = max_tokens
    resp = router.completion(**kwargs)
    return _message_text(resp), _provider_of(resp)


def stream_complete(
    router: Any,
    messages: list[dict[str, str]],
    temperature: float = 0.1,
    max_tokens: int | None = None,
) -> Iterator[str]:
    """Yield answer deltas as they arrive (used by the SSE endpoint)."""
    kwargs: dict[str, Any] = {
        "model": "rag-llm",
        "messages": messages,
        "temperature": temperature,
        "stream": True,
    }
    if max_tokens:
        kwargs["max_tokens"] = max_tokens
    resp = router.completion(**kwargs)
    for chunk in resp:
        try:
            delta = chunk.choices[0].delta.content
        except Exception:  # noqa: BLE001 - tolerate provider-specific chunk shapes
            continue
        if delta:
            yield str(delta)
