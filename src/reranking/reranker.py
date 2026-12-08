"""
Reranker: переупорядочивает найденные chunks более точной моделью.

Поиск по embeddings (bi-encoder) быстрый, но грубый: вопрос и текст кодируются
по отдельности. Cross-encoder читает пару "вопрос + chunk" вместе и точнее
оценивает релевантность, но медленнее - поэтому применяется только к Top-20,
которые уже нашёл retriever.

    rr = Reranker("cross-minilm")
    top5 = rr.rerank(question, hits, top_n=5)

Каждый hit получает поле rerank_score. Ключ "none" - без переранжирования
(нужен как baseline в эксперименте).
"""

RERANKERS = {
    "none": None,
    "cross-minilm": "cross-encoder/ms-marco-MiniLM-L-6-v2",
    "cross-minilm-12": "cross-encoder/ms-marco-MiniLM-L-12-v2",
    "bge-reranker": "BAAI/bge-reranker-base",     # сильнее и крупнее (~1.1 ГБ), того же семейства, что bge-embeddings
}


class Reranker:
    def __init__(self, key: str = "cross-minilm", model=None):
        if key not in RERANKERS:
            raise ValueError(f"неизвестный reranker {key}; доступны {list(RERANKERS)}")
        self.key = key
        self._model = model          # можно подставить заглушку в тестах

    def _load(self):
        if self._model is None and RERANKERS[self.key]:
            from sentence_transformers import CrossEncoder
            self._model = CrossEncoder(RERANKERS[self.key], max_length=512)
        return self._model

    def rerank(self, query: str, hits: list[dict], top_n: int = 5) -> list[dict]:
        if not hits:
            return []
        if self.key == "none":
            out = [dict(h, rerank_score=h["score"]) for h in hits[:top_n]]
        else:
            scores = self._load().predict([(query, h["text"]) for h in hits])
            out = [dict(h, rerank_score=float(s)) for h, s in zip(hits, scores)]
            out.sort(key=lambda h: h["rerank_score"], reverse=True)
            out = out[:top_n]
        for i, h in enumerate(out):
            h["rank"] = i + 1
        return out
