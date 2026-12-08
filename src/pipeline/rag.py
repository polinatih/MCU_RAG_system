"""
Полный RAG-pipeline: вопрос -> retrieval -> фильтры -> reranker -> LLM -> ответ + источники.

Каждый шаг обёрнут в tracer.span(...). По умолчанию трассировка пустая
(NullTracer); для Langfuse подставляется другой tracer (src/tracing).

Параметры берутся из configs/default.json, их можно менять в экспериментах.
"""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
for sub in ("retrieval", "reranking", "generation", "embeddings", "tracing"):
    sys.path.insert(0, str(ROOT / "src" / sub))

from filters import filter_hits  # noqa: E402
from generator import Generator  # noqa: E402
from reranker import Reranker  # noqa: E402
from retriever import Retriever  # noqa: E402
from tracer import NullTracer  # noqa: E402


def load_config(path: Path | None = None) -> dict:
    with open(path or ROOT / "configs" / "default.json", encoding="utf-8") as f:
        return json.load(f)


class RAGPipeline:
    def __init__(self, config: dict | None = None, retriever=None, reranker=None,
                 generator=None, tracer=None):
        self.cfg = config or load_config()
        c = self.cfg
        self.retriever = retriever or Retriever(c["chunking"], c["embedding"])
        self.reranker = reranker or Reranker(c["reranker"])
        self.generator = generator or Generator(c["llm"], c["prompt"])
        self.tracer = tracer or NullTracer()

    def ask(self, question: str) -> dict:
        with self.tracer.root("rag-query", {"question": question}) as root:
            result = self._run(question)
            root["output"] = {"answer": result["answer"], "sources": [x["title"] for x in result["sources"]]}
        self.tracer.flush()
        return result

    def contexts(self, question: str) -> list[dict]:
        """Только поиск + фильтры + reranker (без LLM и без трассировки) - для повторной оценки ответов."""
        c = self.cfg
        hits = self.retriever.search(question, k=c["top_k_retrieve"], tag=c.get("tag_filter"))
        kept = filter_hits(hits, c["min_score"], c["min_chars"], True, c.get("max_per_article"))
        return self.reranker.rerank(question, kept, c["top_n"])

    def _run(self, question: str) -> dict:
        c = self.cfg
        with self.tracer.span("retrieval", {"question": question, "k": c["top_k_retrieve"]}) as s:
            hits = self.retriever.search(question, k=c["top_k_retrieve"], tag=c.get("tag_filter"))
            s["output"] = [(h["article_title"], round(h["score"], 3)) for h in hits]

        with self.tracer.span("filtering", {"min_score": c["min_score"]}) as s:
            kept = filter_hits(hits, c["min_score"], c["min_chars"], True, c.get("max_per_article"))
            s["output"] = f"{len(hits)} -> {len(kept)}"

        with self.tracer.span("reranking", {"reranker": c["reranker"], "top_n": c["top_n"]}) as s:
            top = self.reranker.rerank(question, kept, c["top_n"])
            s["output"] = [(h["article_title"], round(h["rerank_score"], 3)) for h in top]

        with self.tracer.span("generation", {"llm": c["llm"], "prompt": c["prompt"]}) as s:
            result = self.generator.generate(question, top)
            s["input"] = result["messages"]
            s["output"] = result["answer"]

        result["contexts"] = top
        result["retrieved"] = hits
        return result
