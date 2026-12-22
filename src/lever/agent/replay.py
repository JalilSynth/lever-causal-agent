"""Record / replay LLM answers so demos and benchmarks run for free and reproducibly.

``CachedChatModel`` wraps a real LangChain chat model (or ``None``). Every prompt
is hashed; a cached answer is returned when present, otherwise the real model is
called and the answer stored. With ``inner=None`` it is a pure replay model:
an unseen prompt raises ``KeyError``, so a public demo never needs an API key.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path


class _Msg:
    def __init__(self, content: str):
        self.content = content


class CachedChatModel:
    def __init__(self, path: str | Path, inner=None):
        self.path = Path(path)
        self.inner = inner
        self.cache: dict[str, str] = (json.loads(self.path.read_text())
                                      if self.path.exists() else {})

    @staticmethod
    def key(prompt: str) -> str:
        return hashlib.sha256(prompt.encode()).hexdigest()[:24]

    def with_structured_output(self, schema):
        # Force the planner onto its plain-text JSON path, which is what we cache.
        raise NotImplementedError

    def invoke(self, prompt: str):
        k = self.key(str(prompt))
        if k not in self.cache:
            if self.inner is None:
                raise KeyError(f"prompt {k} not in replay cache {self.path}")
            out = self.inner.invoke(prompt)
            self.cache[k] = getattr(out, "content", str(out))
            self.save()
        return _Msg(self.cache[k])

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(self.cache, indent=1, ensure_ascii=False))


def cached_planner_factory(path, provider=None, model=None):
    """Planner factory for ``run_bench``: the ``llm`` analyst goes through the cache."""
    from lever.agent.planner import LLMPlanner
    from lever.bench.run import make_planner

    def make(name: str):
        if name != "llm":
            return make_planner(name)
        try:
            from lever.agent.llm import get_chat_model

            inner = get_chat_model(provider, model)
        except Exception:  # noqa: BLE001 - no provider installed: replay only
            inner = None
        return LLMPlanner(CachedChatModel(path, inner), name=f"llm:{provider or 'default'}")

    return make
