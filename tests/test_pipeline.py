"""Тест pipeline на заглушках (без моделей и без сети). Запуск: pixi run -e dev pytest"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src" / "pipeline"))
for sub in ("reranking", "generation"):
    sys.path.insert(0, str(ROOT / "src" / sub))

from filters import filter_hits  # noqa: E402
from generator import NO_ANSWER_MARK, NO_ANSWER_TEXT, Generator  # noqa: E402
from rag import RAGPipeline  # noqa: E402
from reranker import Reranker  # noqa: E402


def H(title, text, score, section=""):
    return {"rank": 0, "chunk_id": title + text[:5], "text": text, "score": score,
            "article_title": title, "article_url": f"http://x/{title}", "tag": "film", "section": section}


HITS = [H("Thor", "Thor was directed by Kenneth Branagh in 2011 and stars Chris Hemsworth", 0.6),
        H("Iron Man", "Iron Man was directed by Jon Favreau and released in 2008 by Paramount", 0.5),
        H("Iron Man", "Iron Man was directed by Jon Favreau and released in 2008 by Paramount", 0.5),
        H("Loki", "short", 0.4)]


class FakeRetriever:
    def search(self, q, k=5, tag=None):
        return [dict(h) for h in HITS][:k]


class FakeCross:
    def predict(self, pairs):          # "ценит" тексты со словом Favreau
        return [1.0 if "Favreau" in t else 0.0 for _, t in pairs]


CFG = {"chunking": "x", "embedding": "y", "top_k_retrieve": 20, "min_score": 0.0, "min_chars": 20,
       "max_per_article": 3, "reranker": "cross-minilm", "top_n": 2, "llm": "m", "prompt": "strict"}


def test_filters():
    out = filter_hits(HITS, min_score=0.45, min_chars=20)
    assert [h["article_title"] for h in out] == ["Thor", "Iron Man"]       # дубль и короткий убраны


def test_reranker_reorders():
    rr = Reranker("cross-minilm", model=FakeCross())
    out = rr.rerank("who directed Iron Man", [dict(h) for h in HITS[:2]], top_n=2)
    assert out[0]["article_title"] == "Iron Man" and out[0]["rank"] == 1


def test_pipeline_answers_with_sources():
    gen = Generator(llm=lambda model, msgs: "Jon Favreau directed it [1].")
    p = RAGPipeline(CFG, FakeRetriever(), Reranker("cross-minilm", model=FakeCross()), gen)
    r = p.ask("Who directed Iron Man?")
    assert r["answered"] and r["sources"][0]["title"] == "Iron Man"
    assert "Favreau" in r["answer"]


def test_pipeline_insufficient_info():
    gen = Generator(llm=lambda model, msgs: NO_ANSWER_MARK)
    p = RAGPipeline(CFG, FakeRetriever(), Reranker("none"), gen)
    r = p.ask("capital of Australia?")
    assert not r["answered"] and r["answer"] == NO_ANSWER_TEXT and r["sources"] == []


def test_llm_not_called_without_context():
    def boom(model, msgs):
        raise AssertionError("LLM не должен вызываться")
    cfg = dict(CFG, min_score=0.99)
    p = RAGPipeline(cfg, FakeRetriever(), Reranker("none"), Generator(llm=boom))
    assert not p.ask("anything")["answered"]


def test_native_citation_format_is_normalized():
    gen = Generator(llm=lambda model, msgs: "Jon Favreau directed it【2†L1-L4】 and 【2】.")
    p = RAGPipeline(CFG, FakeRetriever(), Reranker("none"), gen)
    r = p.ask("Who directed Iron Man?")
    assert "[2]" in r["answer"] and "【" not in r["answer"]
    assert len(r["sources"]) == 1               # только процитированный chunk, а не все


def test_threshold_sweep():
    sys.path.insert(0, str(ROOT / "src" / "evaluation"))
    from calibrate_threshold import sweep
    rows = sweep({"answerable": [0.8, 0.7], "unanswerable": [0.5, 0.65]}, [0.6, 0.75])
    assert rows[0] == {"threshold": 0.6, "answerable_kept": 1.0, "unanswerable_blocked": 0.5}
    assert rows[1] == {"threshold": 0.75, "answerable_kept": 0.5, "unanswerable_blocked": 1.0}
