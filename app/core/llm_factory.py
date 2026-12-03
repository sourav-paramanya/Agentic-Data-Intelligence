"""Provider-agnostic LLM factory supporting dual-tier Fast/Reasoning routing."""

from typing import Literal

from langchain_core.language_models.chat_models import BaseChatModel

from app.core.config import Settings, get_settings


def get_llm(
    tier: Literal["fast", "reasoning"] = "reasoning",
    streaming: bool = False,
    settings: Settings | None = None,
) -> BaseChatModel:
    """Instantiate a LangChain BaseChatModel for the requested tier and configured provider."""
    cfg = settings or get_settings()
    model_name = cfg.FAST_LLM_MODEL if tier == "fast" else cfg.REASONING_LLM_MODEL
    api_key = cfg.LLM_API_KEY.get_secret_value() if cfg.LLM_API_KEY else None
    provider = cfg.LLM_PROVIDER

    if provider in ("openai", "openai_compatible"):
        from langchain_openai import ChatOpenAI

        kwargs: dict = {
            "model": model_name,
            "temperature": cfg.LLM_TEMPERATURE,
            "streaming": streaming,
        }
        if streaming:
            kwargs["stream_usage"] = True
        if api_key:
            kwargs["api_key"] = api_key
        if cfg.LLM_BASE_URL:
            kwargs["base_url"] = cfg.LLM_BASE_URL
            if "opencode.ai" in cfg.LLM_BASE_URL:
                kwargs["default_headers"] = {
                    "x-opencode-session": "agentic-data-intelligence"
                }
        return ChatOpenAI(**kwargs)

    if provider == "anthropic":
        from langchain_anthropic import ChatAnthropic

        kwargs = {
            "model": model_name,
            "temperature": cfg.LLM_TEMPERATURE,
            "streaming": streaming,
        }
        if api_key:
            kwargs["api_key"] = api_key
        return ChatAnthropic(**kwargs)

    if provider == "google_genai":
        from langchain_google_genai import ChatGoogleGenerativeAI

        kwargs = {
            "model": model_name,
            "temperature": cfg.LLM_TEMPERATURE,
        }
        if api_key:
            kwargs["google_api_key"] = api_key
        return ChatGoogleGenerativeAI(**kwargs)

    if provider == "ollama":
        from langchain_ollama import ChatOllama

        kwargs = {
            "model": model_name,
            "temperature": cfg.LLM_TEMPERATURE,
        }
        if cfg.LLM_BASE_URL:
            kwargs["base_url"] = cfg.LLM_BASE_URL
        return ChatOllama(**kwargs)

    raise ValueError(f"Unsupported LLM_PROVIDER: {provider}")
