"""
Подбор порога min_score (cosine similarity) для защиты от вопросов без ответа.

Для каждого вопроса берём score лучшего найденного chunk. У вопросов с ответом
он должен быть выше, чем у вопросов без ответа. Для каждого порога считаем:
  answerable_kept  - доля вопросов С ответом, которые порог пропускает (хотим ~1);
  unanswerable_blocked - доля вопросов БЕЗ ответа, которые порог отсекает (хотим ~1).

Запуск: pixi run python src/evaluation/calibrate_threshold.py [--strategy headers --model bge]
Результат: таблица в консоли + experiments/threshold_calibration.csv
"""

import argparse
import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src" / "retrieval"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from eval_retrieval import load_questions  # noqa: E402
from retriever import Retriever  # noqa: E402


def sweep(top1: dict[str, list[float]], thresholds: list[float]) -> list[dict]:
    ans, no = top1["answerable"], top1["unanswerable"]
    rows = []
    for t in thresholds:
        rows.append({
            "threshold": round(t, 2),
            "answerable_kept": round(sum(s >= t for s in ans) / len(ans), 3),
            "unanswerable_blocked": round(sum(s < t for s in no) / len(no), 3),
        })
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--strategy", default="headers")
    ap.add_argument("--model", default="bge")
    args = ap.parse_args()

    r = Retriever(args.strategy, args.model)
    top1 = {"answerable": [], "unanswerable": []}
    for q in load_questions(ROOT / "data" / "eval" / "questions.jsonl"):
        hits = r.search(q["question"], k=1)
        kind = "unanswerable" if q["type"] == "no_answer" else "answerable"
        top1[kind].append(hits[0]["score"])
        print(f"{kind:13s} {hits[0]['score']:.3f}  {q['question'][:70]}")

    for kind, v in top1.items():
        print(f"\n{kind}: min={min(v):.3f} mean={sum(v)/len(v):.3f} max={max(v):.3f}")
    rows = sweep(top1, [x / 100 for x in range(40, 86, 5)])
    print("\nпорог  с_ответом_пропущено  без_ответа_отсечено")
    for row in rows:
        print(f"{row['threshold']:.2f}   {row['answerable_kept']:.3f}                {row['unanswerable_blocked']:.3f}")
    out = ROOT / "experiments" / "threshold_calibration.csv"
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"\nСохранено в {out}")


if __name__ == "__main__":
    main()
