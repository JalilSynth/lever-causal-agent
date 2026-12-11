"""Swappable, free-tier-friendly LLM providers.

- ``ollama`` (default, local, free): ``LEVER_OLLAMA_MODEL`` (default ``qwen3:8b``).
- ``groq`` (free tier): needs ``GROQ_API_KEY``; ``LEVER_GROQ_MODEL``.
- ``gemini`` (free tier): needs ``GOOGLE_API_KEY``; ``LEVER_GEMINI_MODEL``.

Install extras with ``pip install -e .[agent]`` (and ``langchain-google-genai`` for Gemini).
"""

from __future__ import annotations

import os


def get_chat_model(provider: str | None = None, model: str | None = None, temperature: float = 0):
    provider = (provider or os.getenv("LEVER_LLM_PROVIDER", "ollama")).lower()
    if provider == "ollama":
        from langchain_ollama import ChatOllama

        return ChatOllama(model=model or os.getenv("LEVER_OLLAMA_MODEL", "qwen3:8b"),
                          temperature=temperature)
    if provider == "groq":
        from langchain_groq import ChatGroq

        return ChatGroq(model=model or os.getenv("LEVER_GROQ_MODEL", "llama-3.3-70b-versatile"),
                        temperature=temperature)
    if provider == "gemini":
        from langchain_google_genai import ChatGoogleGenerativeAI

        return ChatGoogleGenerativeAI(model=model or os.getenv("LEVER_GEMINI_MODEL",
                                                               "gemini-2.5-flash"),
                                      temperature=temperature)
    raise ValueError(f"unknown provider {provider!r} (ollama | groq | gemini)")
