"""
Трассировка pipeline в Langfuse.

Каждый вопрос = один trace "rag-query", внутри него шаги:
retrieval -> filtering -> reranking -> generation (с входом/выходом и временем).

Ключи берутся из переменных окружения (в код не пишем!):
  LANGFUSE_PUBLIC_KEY, LANGFUSE_SECRET_KEY, LANGFUSE_HOST (по умолчанию cloud.langfuse.com)
Если ключей нет - используется пустой NullTracer, pipeline работает как обычно.
"""

import os
from contextlib import contextmanager

# тип наблюдения в Langfuse для каждого шага
STEP_TYPES = {"retrieval": "retriever", "generation": "generation"}


class NullTracer:
    @contextmanager
    def root(self, name, input=None):
        yield {}

    @contextmanager
    def span(self, name, input=None):
        yield {}

    def flush(self):
        pass


class LangfuseTracer:
    def __init__(self, client=None):
        if client is None:
            from langfuse import get_client
            client = get_client()
        self.lf = client

    @contextmanager
    def _observe(self, name, input, as_type, **kwargs):
        with self.lf.start_as_current_observation(name=name, as_type=as_type, input=input, **kwargs) as obs:
            out = {}
            try:
                yield out
            except Exception as e:
                obs.update(level="ERROR", status_message=str(e))
                raise
            finally:
                upd = {"output": out.get("output")}
                if "input" in out:
                    upd["input"] = out["input"]
                obs.update(**upd)

    def root(self, name, input=None):
        return self._observe(name, input, "span")

    def span(self, name, input=None):
        as_type = STEP_TYPES.get(name, "span")
        extra = {"model": (input or {}).get("llm")} if as_type == "generation" else {}
        return self._observe(name, input, as_type, **extra)

    def flush(self):
        self.lf.flush()


def make_tracer():
    if os.environ.get("LANGFUSE_PUBLIC_KEY") and os.environ.get("LANGFUSE_SECRET_KEY"):
        os.environ.setdefault("LANGFUSE_HOST", "https://cloud.langfuse.com")
        return LangfuseTracer()
    return NullTracer()
