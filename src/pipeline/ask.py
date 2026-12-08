"""Задать вопрос из терминала:  pixi run python src/pipeline/ask.py "Who directed Iron Man?" """

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tracing"))
from rag import RAGPipeline  # noqa: E402
from tracer import make_tracer  # noqa: E402

if __name__ == "__main__":
    question = " ".join(sys.argv[1:]) or "Who directed Iron Man?"
    r = RAGPipeline(tracer=make_tracer()).ask(question)
    print("\nОТВЕТ:", r["answer"])
    print("\nИСТОЧНИКИ:")
    for s in r["sources"]:
        print(" -", s["title"], s["url"])
    print("\nКонтекст (после reranker):")
    for h in r["contexts"]:
        print(f"  {h['rank']}. {h['article_title']}  vec={h['score']:.3f}  rerank={h['rerank_score']:.3f}")
