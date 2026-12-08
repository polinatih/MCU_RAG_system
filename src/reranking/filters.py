"""
Фильтрация найденных chunks ДО передачи в LLM.

  min_score  - порог cosine similarity: слишком далёкие chunks отбрасываются
               (главная защита от ответов на вопросы, которых нет в базе);
  min_chars  - слишком короткие chunks (заголовки, обрывки) бесполезны;
  dedup      - одинаковый текст (бывает при overlap) берётся один раз;
  max_per_article - не даём одной длинной статье занять весь контекст.
"""


def filter_hits(hits: list[dict], min_score: float = 0.0, min_chars: int = 0,
                dedup: bool = True, max_per_article: int | None = None) -> list[dict]:
    out, seen, per_article = [], set(), {}
    for h in hits:
        if h["score"] < min_score or len(h["text"]) < min_chars:
            continue
        key = h["text"].strip().lower()
        if dedup and key in seen:
            continue
        n = per_article.get(h["article_title"], 0)
        if max_per_article and n >= max_per_article:
            continue
        seen.add(key)
        per_article[h["article_title"]] = n + 1
        out.append(h)
    return out
