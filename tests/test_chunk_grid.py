"""Тесты нарезки с разным размером/overlap и сборки сводной таблицы."""

import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src" / "preprocessing"))
sys.path.insert(0, str(ROOT / "src" / "evaluation"))
from preprocess_grid import grid_name, run  # noqa: E402
from summarize_runs import summarize_dir  # noqa: E402


def test_grid_chunking(tmp_path):
    raw = tmp_path / "raw"
    raw.mkdir()
    words = " ".join(f"word{i}" for i in range(1200))            # ~8000 символов
    (raw / "a.json").write_text(json.dumps({"title": "A", "url": "u", "tag": "film", "content": words}), encoding="utf-8")
    out = tmp_path / "processed"
    stats = run(raw, out, [(250, 0), (1000, 0), (500, 0), (500, 200)])
    n = {k: v[0] for k, v in stats.items()}
    assert n["fixed_s250_o0"] > n["fixed_s500_o0"] > n["fixed_s1000_o0"]      # меньше размер -> больше chunks
    assert n["fixed_s500_o200"] > n["fixed_s500_o0"]                           # overlap добавляет chunks
    first = json.loads((out / f"{grid_name(250, 0)}.jsonl").read_text(encoding="utf-8").splitlines()[0])
    assert first["strategy"] == "fixed_s250_o0" and first["chunk_id"].startswith("A__fixed_s250_o0__")
    assert len(first["text"]) <= 250


def test_summarize_dir(tmp_path):
    rows = [{"id": "a", "type": "factual", "answered": 1, "latency_s": 1.0, "answer": "x", "correct": 1, "faithful": 1},
            {"id": "b", "type": "no_answer", "answered": 0, "latency_s": 0.1, "answer": "n", "refused_correctly": 1}]
    p = tmp_path / "generation_gpt-oss-120b_strict2_n5_s0p65_none.csv"
    with open(p, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["id", "type", "answered", "latency_s", "answer", "correct", "faithful", "refused_correctly"])
        w.writeheader()
        w.writerows(rows)
    (tmp_path / "generation_summary.csv").write_text("x", encoding="utf-8")
    res = summarize_dir(tmp_path)
    assert len(res) == 1 and res[0]["prompt"] == "strict2" and res[0]["top_n"] == 5 and res[0]["min_score"] == 0.65
    assert res[0]["correct_rate"] == 1.0 and res[0]["refusal_rate"] == 1.0
