"""Тест оценки генерации на заглушках (без сети)."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src" / "evaluation"))
from eval_generation import call_with_retry, parse_judge, run_variant, summarize  # noqa: E402

QS = [
    {"id": "a", "type": "factual", "question": "q1", "expected_answer": "x"},
    {"id": "b", "type": "factual", "question": "q2", "expected_answer": "y"},
    {"id": "c", "type": "no_answer", "question": "q3", "expected_answer": ""},
    {"id": "d", "type": "no_answer", "question": "q4", "expected_answer": ""},
]


class FakePipe:
    ANS = {"q1": True, "q2": False, "q3": False, "q4": True}   # q2 - ложный отказ, q4 - выдумка

    def ask(self, q):
        return {"answered": self.ANS[q], "answer": "ans " + q, "contexts": [{"text": "ctx"}]}


def test_parse_judge():
    assert parse_judge('blah {"correct": 1, "faithful": 0} end') == {"correct": 1, "faithful": 0}
    assert parse_judge("not json")["judge_error"] == 1


def test_summary_numbers():
    rows = run_variant(FakePipe(), QS, judge_llm=lambda m, msgs: '{"correct": 1, "faithful": 1}')
    s = summarize(rows)
    assert s["correct_rate"] == 0.5          # верен 1 из 2 вопросов с ответом
    assert s["false_refusal_rate"] == 0.5    # q2 отказ зря
    assert s["refusal_rate"] == 0.5          # q3 отказ верный, q4 нет
    assert s["faithful_rate"] == 1.0


def test_retry_on_rate_limit(monkeypatch):
    calls = {"n": 0}

    def flaky(model, msgs):
        calls["n"] += 1
        if calls["n"] < 3:
            raise RuntimeError("Error code: 429 rate limit")
        return "ok"
    import eval_generation
    monkeypatch.setattr(eval_generation.time, "sleep", lambda s: None)
    assert call_with_retry(flaky, "m", []) == "ok" and calls["n"] == 3


def test_resume_from_checkpoint():
    saved = []
    rows = run_variant(FakePipe(), QS[:1], judge_llm=lambda m, msgs: '{"correct": 1, "faithful": 1}', on_row=saved.append)
    assert len(saved) == 1
    # второй запуск: вопрос a уже посчитан и пайплайн для него не вызывается
    class Boom(FakePipe):
        def ask(self, q):
            assert q != "q1", "уже посчитанный вопрос не должен считаться заново"
            return super().ask(q)
    rows2 = run_variant(Boom(), QS[:2], judge_llm=lambda m, msgs: '{"correct": 1, "faithful": 1}',
                        done={"a": saved[0]})
    assert [r["id"] for r in rows2] == ["a", "b"]


def test_daily_limit_is_not_retried(monkeypatch):
    monkeypatch.setattr("eval_generation.time.sleep", lambda s: (_ for _ in ()).throw(AssertionError("sleep")))
    def llm(m, msgs):
        raise RuntimeError("Исчерпан дневной лимит Groq ... rate_limit_exceeded")
    try:
        call_with_retry(llm, "m", [])
        assert False
    except RuntimeError as e:
        assert "дневной лимит" in str(e)


def test_judge_sees_full_context():
    seen = {}
    def llm(m, msgs):
        seen["u"] = msgs[1]["content"]
        return '{"correct": 1, "faithful": 1}'
    from eval_generation import judge
    judge(llm, "q", "ref", [{"text": "A" * 2500 + " THE-FACT"}], "ans")
    assert "THE-FACT" in seen["u"]


def test_rejudge_reuses_answers_and_skips_generator():
    from eval_generation import rejudge

    class P:
        def contexts(self, q):
            return [{"text": "ctx"}]
    rows = [{"id": "a", "type": "factual", "answered": 1, "answer": "x", "correct": 0, "faithful": 0, "latency_s": 1.0},
            {"id": "c", "type": "no_answer", "answered": 0, "answer": "n", "refused_correctly": 1, "latency_s": 1.0}]
    qs = [{"id": "a", "type": "factual", "question": "q1", "expected_answer": "x"},
          {"id": "c", "type": "no_answer", "question": "q3", "expected_answer": ""}]
    out = rejudge(P(), qs, rows, judge_llm=lambda m, msgs: '{"correct": 1, "faithful": 1}')
    assert out[0]["correct"] == 1 and out[0]["faithful"] == 1 and out[1]["refused_correctly"] == 1
