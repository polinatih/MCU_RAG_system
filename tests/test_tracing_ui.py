"""Тесты трассировки (на подставном клиенте Langfuse) и UI (streamlit AppTest). Запуск: pixi run -e dev pytest"""

import sys
from contextlib import contextmanager
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for sub in ("pipeline", "tracing", "reranking", "generation", "ui"):
    sys.path.insert(0, str(ROOT / "src" / sub))

from generator import Generator  # noqa: E402
from rag import RAGPipeline  # noqa: E402
from reranker import Reranker  # noqa: E402
from tracer import LangfuseTracer  # noqa: E402
from test_pipeline import CFG, FakeRetriever  # noqa: E402


class FakeObs:
    def __init__(self, log, name, as_type, kw):
        self.log, self.name, self.as_type, self.kw = log, name, as_type, kw
        self.updates = {}

    def update(self, **kw):
        self.updates.update(kw)


class FakeLangfuse:
    def __init__(self):
        self.log, self.flushed = [], False

    @contextmanager
    def start_as_current_observation(self, name, as_type="span", input=None, **kw):
        obs = FakeObs(self.log, name, as_type, dict(kw, input=input))
        self.log.append(obs)
        yield obs

    def flush(self):
        self.flushed = True


def _pipe(client):
    gen = Generator(llm=lambda m, msgs: "Jon Favreau directed it [1].")
    return RAGPipeline(dict(CFG, reranker="none"), FakeRetriever(), Reranker("none"), gen, tracer=LangfuseTracer(client))


def test_every_step_is_traced():
    lf = FakeLangfuse()
    _pipe(lf).ask("Who directed Iron Man?")
    assert [o.name for o in lf.log] == ["rag-query", "retrieval", "filtering", "reranking", "generation"]
    gen = lf.log[-1]
    assert gen.as_type == "generation" and gen.kw["model"] == "m"
    assert "Favreau" in gen.updates["output"] and gen.updates["input"]   # промпт записан
    assert "answer" in lf.log[0].updates["output"] and lf.flushed


def test_error_is_recorded():
    lf = FakeLangfuse()
    def boom(m, msgs):
        raise RuntimeError("groq down")
    p = RAGPipeline(CFG, FakeRetriever(), Reranker("none"), Generator(llm=boom), tracer=LangfuseTracer(lf))
    try:
        p.ask("q")
        assert False
    except RuntimeError:
        pass
    assert lf.log[-1].updates["level"] == "ERROR"


def test_ui_renders_answer_and_sources(monkeypatch):
    from streamlit.testing.v1 import AppTest
    import backend
    monkeypatch.setattr(backend, "build_pipeline", lambda: _pipe(FakeLangfuse()))
    at = AppTest.from_file(str(ROOT / "src" / "ui" / "app.py"), default_timeout=30).run()
    assert not at.exception
    at.text_input[0].set_value("Who directed Iron Man?")
    at.button[0].click().run()
    assert not at.exception
    assert any("Favreau" in m.value for m in at.markdown)
    assert any("Iron Man" in m.value and "http" in m.value for m in at.markdown)
