"""Создание pipeline для UI (модели грузятся один раз и кэшируются)."""

import sys
from pathlib import Path

for sub in ("pipeline", "tracing", "reranking"):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / sub))

from rag import RAGPipeline, load_config  # noqa: E402
from reranker import Reranker  # noqa: E402
from tracer import make_tracer  # noqa: E402


def build_pipeline():
    return RAGPipeline(load_config(), tracer=make_tracer())


def apply_settings(pipe, top_k, top_n, min_score, reranker_key, llm):
    """Меняет параметры уже загруженного pipeline без перезагрузки моделей."""
    pipe.cfg.update(top_k_retrieve=top_k, top_n=top_n, min_score=min_score, reranker=reranker_key, llm=llm)
    if pipe.reranker.key != reranker_key:
        pipe.reranker = Reranker(reranker_key)
    pipe.generator.model = llm
