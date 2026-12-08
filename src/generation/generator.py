"""
Генерация ответа через Groq (бесплатный API, открытые модели Llama).

Ключ берётся из переменной окружения GROQ_API_KEY (в код его не пишем!).

Защита от выдумок (hallucination):
  1. system prompt: отвечать ТОЛЬКО по контексту; нет ответа - фиксированная фраза;
  2. temperature = 0;
  3. если после фильтрации контекста нет, LLM вообще не вызывается;
  4. ответ содержит ссылки [1], [2] на источники, их можно проверить.
"""

import os
import re
import time

NO_ANSWER_MARK = "INSUFFICIENT_INFORMATION"
NO_ANSWER_TEXT = "I don't have enough information in the knowledge base to answer this question."

PROMPTS = {
    "strict": (
        "You are a question-answering assistant for a knowledge base about the Marvel Cinematic Universe.\n"
        "Rules:\n"
        "1. Answer ONLY using the numbered context passages below. Never use outside knowledge.\n"
        f"2. If the passages do not contain the answer, reply with exactly: {NO_ANSWER_MARK}\n"
        "3. Be concise. After each fact, cite the passage number in plain square brackets, e.g. [1] or [2][3]. "
        "Use ONLY this citation format; never use other markers such as 【1†...】.\n"
        "4. Do not invent names, dates or numbers that are not in the passages."
    ),
    "strict2": (
        "You are a question-answering assistant for a knowledge base about the Marvel Cinematic Universe.\n"
        "Rules:\n"
        "1. Answer ONLY using the numbered context passages below. Never use outside knowledge.\n"
        f"2. If the passages do not contain the answer, reply with exactly: {NO_ANSWER_MARK}\n"
        "3. If the question mentions a film, character or fact that does NOT appear in the passages "
        "(for example a film that does not exist), reply with exactly "
        f"{NO_ANSWER_MARK}. Never substitute a similar-sounding item or reinterpret the question.\n"
        "4. Be concise. After each fact, cite the passage number in plain square brackets, e.g. [1] or [2][3]. "
        "Use ONLY this citation format; never use other markers such as 【1†...】.\n"
        "5. Do not invent names, dates or numbers that are not in the passages. Copy numbers exactly as written."
    ),
    "basic": (
        "Answer the question using the context. If the context does not help, say you do not know."
    ),
}

DEFAULT_LLM = "openai/gpt-oss-120b"


def format_context(hits: list[dict], max_chars: int = 3000) -> str:
    parts = []
    for i, h in enumerate(hits, 1):
        title = h["article_title"] + (f" / {h['section']}" if h.get("section") else "")
        parts.append(f"[{i}] ({title})\n{h['text'][:max_chars]}")
    return "\n\n".join(parts)


WAIT_TOTAL = 0.0     # сколько секунд суммарно ждали лимит Groq (чтобы не засчитывать ожидание во время ответа)
MAX_WAIT_S = 180      # дольше этого не ждём и останавливаемся (режим --patient в eval поднимает до часа)


def parse_retry_after(msg: str):
    """Из текста ошибки Groq ('Please try again in 1m3.2s') достаёт паузу в секундах."""
    m = re.search(r"try again in\s+(?:(\d+)h)?(?:(\d+)m(?!s))?(?:([\d.]+)(ms|s))?", msg)
    if not m or not any(m.groups()[:3]):
        return None
    h, mi, sec, unit = m.groups()
    total = int(h or 0) * 3600 + int(mi or 0) * 60
    if sec:
        total += float(sec) / (1000 if unit == "ms" else 1)
    return total


def groq_chat(model: str, messages: list[dict], temperature: float = 0.0, max_tokens: int = 1500) -> str:
    global WAIT_TOTAL
    key = os.environ.get("GROQ_API_KEY")
    if not key:
        raise RuntimeError("Не задана переменная окружения GROQ_API_KEY")
    from groq import Groq
    client = Groq(api_key=key, max_retries=0)      # повторы делаем сами, чтобы видеть причину ожидания
    extra = {}
    if model.startswith("openai/gpt-oss"):
        # reasoning-модели: короткие размышления, иначе токены уйдут на "думание"
        extra["extra_body"] = {"reasoning_effort": "low"}
    for attempt in range(60 if MAX_WAIT_S > 180 else 8):
        try:
            resp = client.chat.completions.create(
                model=model, messages=messages, temperature=temperature, max_tokens=max_tokens, **extra)
            break
        except Exception as e:
            msg = str(e)
            if "429" not in msg and "rate_limit" not in msg.lower():
                raise
            wait = parse_retry_after(msg)
            if wait is not None and wait > MAX_WAIT_S:
                raise RuntimeError(f"Исчерпан дневной лимит Groq (ждать {wait/60:.0f} мин). "
                                   f"Попробуйте другую модель или завтра. Текст ошибки: {msg[:300]}")
            wait = min((wait or 10) + 1, max(MAX_WAIT_S, 120))
            print(f"  [лимит Groq] жду {wait:.0f} с (попытка {attempt + 1})", flush=True)
            time.sleep(wait)
            WAIT_TOTAL += wait
    else:
        raise RuntimeError("Groq: лимит запросов не снимается после многих попыток")
    text = (resp.choices[0].message.content or "").strip()
    if not text:
        raise RuntimeError("Модель вернула пустой ответ (возможно, не хватило max_tokens)")
    return text


class Generator:
    def __init__(self, model: str = DEFAULT_LLM, prompt: str = "strict", llm=None):
        self.model, self.prompt = model, prompt
        self.llm = llm or groq_chat            # llm(model, messages) -> str; подменяется в тестах

    def build_messages(self, question: str, hits: list[dict]) -> list[dict]:
        user = f"Context:\n{format_context(hits)}\n\nQuestion: {question}"
        return [{"role": "system", "content": PROMPTS[self.prompt]},
                {"role": "user", "content": user}]

    def generate(self, question: str, hits: list[dict]) -> dict:
        if not hits:
            return {"answer": NO_ANSWER_TEXT, "answered": False, "sources": [], "messages": []}
        messages = self.build_messages(question, hits)
        raw = self.llm(self.model, messages)
        if NO_ANSWER_MARK in raw:
            return {"answer": NO_ANSWER_TEXT, "answered": False, "sources": [], "messages": messages, "raw": raw}
        # модель иногда использует свой формат ссылок 【1†L1-L4】 - приводим к [1]
        raw = re.sub(r"【(\d+)(?:†[^】]*)?】", r"[\1]", raw)
        cited = sorted({int(n) for n in re.findall(r"\[(\d+)\]", raw) if 0 < int(n) <= len(hits)})
        used = [hits[i - 1] for i in cited] or hits
        sources, seen = [], set()
        for h in used:
            if h["article_title"] not in seen:
                seen.add(h["article_title"])
                sources.append({"title": h["article_title"], "url": h["article_url"]})
        return {"answer": raw, "answered": True, "sources": sources, "messages": messages, "raw": raw}
