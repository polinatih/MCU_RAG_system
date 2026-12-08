"""
Дополнительная нарезка для эксперимента "размер chunk и overlap" (пункты 6 и 14 задания).

Основные 4 стратегии (preprocess.py) не трогаем. Здесь делаем дополнительные файлы
data/processed/fixed_s<размер>_o<overlap>.jsonl, чтобы сравнить:
  размер chunk при overlap=0:      250 / 500 (это "fixed") / 1000
  overlap при размере 500:         0 (это "fixed") / 50 / 100 (это "fixed_overlap") / 200

Запуск:  pixi run python src/preprocessing/preprocess_grid.py
         pixi run python src/preprocessing/preprocess_grid.py --grid 250:0 500:50
"""

import argparse
import glob
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import preprocess as pp  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_GRID = [(250, 0), (1000, 0), (500, 50), (500, 200)]


def grid_name(size: int, overlap: int) -> str:
    return f"fixed_s{size}_o{overlap}"


def chunk(text: str, size: int, overlap: int) -> list[str]:
    return pp.chunk_fixed(text, size) if overlap == 0 else pp.chunk_fixed_overlap(text, size, overlap)


def run(raw_dir: Path, out_dir: Path, grid) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    articles = [json.load(open(p, encoding="utf-8")) for p in glob.glob(str(raw_dir / "*.json"))]
    print(f"Загружено статей: {len(articles)}")
    stats = {}
    for size, overlap in grid:
        name = grid_name(size, overlap)
        n = total = 0
        with open(out_dir / f"{name}.jsonl", "w", encoding="utf-8") as f:
            for a in articles:
                title = a.get("title", "unknown")
                text = pp.clean_text(a.get("content", ""))
                for idx, c in enumerate(chunk(text, size, overlap)):
                    f.write(json.dumps({
                        "chunk_id": pp.make_chunk_id(title, name, idx), "article_title": title,
                        "article_url": a.get("url", ""), "tag": a.get("tag", ""), "strategy": name,
                        "chunk_index": idx, "text": c}, ensure_ascii=False) + "\n")
                    n += 1
                    total += len(c)
        stats[name] = (n, total / n if n else 0)
        print(f"{name:18s}: {n:6d} chunks, средняя длина {stats[name][1]:.0f} симв.")
    return stats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--grid", nargs="+", default=[f"{s}:{o}" for s, o in DEFAULT_GRID], help="размер:overlap")
    args = ap.parse_args()
    grid = [tuple(map(int, g.split(":"))) for g in args.grid]
    run(ROOT / "data" / "raw", ROOT / "data" / "processed", grid)


if __name__ == "__main__":
    main()
