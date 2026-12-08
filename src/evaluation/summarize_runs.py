"""
Пересобирает experiments/generation_summary.csv из готовых файлов generation_<вариант>.csv
БЕЗ вызова LLM (токены не тратятся). Заодно считает медианное время ответа,
которое устойчиво к разовым зависаниям (ожидание лимита, сон компьютера).

Запуск: pixi run python src/evaluation/summarize_runs.py
"""

import csv
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from eval_generation import summarize, write_csv  # noqa: E402

NAME = re.compile(r"^generation_(?P<llm>.+?)_(?P<prompt>strict2|strict|basic)_n(?P<top_n>\d+)_s(?P<ms>[\dp]+)_(?P<rk>[\w-]+)\.csv$")


def load_rows(path: Path) -> list[dict]:
    rows = list(csv.DictReader(open(path, encoding="utf-8")))
    for r in rows:
        for k in ("answered", "correct", "faithful", "refused_correctly"):
            if r.get(k, "") != "":
                r[k] = int(r[k])
        r["latency_s"] = float(r["latency_s"])
    return rows


def summarize_dir(exp_dir: Path) -> list[dict]:
    out = []
    for path in sorted(exp_dir.glob("generation_*.csv")):
        m = NAME.match(path.name)
        if not m or path.name.endswith(".old.csv") or path.name == "generation_summary.csv":
            continue
        d = m.groupdict()
        out.append({"variant": path.stem.replace("generation_", ""), "llm": d["llm"], "prompt": d["prompt"],
                    "top_n": int(d["top_n"]), "min_score": float(d["ms"].replace("p", ".")),
                    "reranker": d["rk"], **summarize(load_rows(path))})
    return out


if __name__ == "__main__":
    rows = summarize_dir(ROOT / "experiments")
    write_csv(ROOT / "experiments" / "generation_summary.csv", rows)
    for r in rows:
        print(r["variant"], {k: r[k] for k in ("correct_rate", "faithful_rate", "false_refusal_rate", "refusal_rate", "median_latency_s")})
