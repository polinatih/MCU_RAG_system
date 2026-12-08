"""
Оценка ЦЕЛОГО pipeline (поиск + LLM) на data/eval/questions.jsonl.

Для каждого варианта настроек (LLM, промпт, top_n, порог) каждый вопрос
прогоняется через pipeline, затем ответ оценивает LLM-судья (Groq):
  correct  - совпадает ли ответ по смыслу с эталоном (только вопросы с ответом);
  faithful - все ли утверждения ответа подтверждены переданным контекстом
             (то есть нет выдумок; считается для ответов, не для отказов).
Для вопросов БЕЗ ответа считается, отказалась ли система отвечать.

Метрики варианта (experiments/generation_summary.csv):
  correct_rate         - доля верных ответов на вопросы с ответом;
  faithful_rate        - доля ответов без выдумок;
  false_refusal_rate   - как часто отказ на вопрос, ответ на который ЕСТЬ;
  refusal_rate         - как часто верный отказ на вопрос, ответа на который НЕТ;
  avg_latency_s        - среднее время ответа.

Лимиты бесплатного Groq (токены в сутки, отдельно на каждую модель!): генератор и судья
поэтому разные модели. Прогресс сохраняется после каждого вопроса (generation_<имя>.partial.jsonl),
после обрыва повторный запуск продолжает с того же места.

Запуск (нужен GROQ_API_KEY):
  pixi run python src/evaluation/eval_generation.py --limit 10          # проба
  pixi run python src/evaluation/eval_generation.py                     # сетка по умолчанию
  pixi run python src/evaluation/eval_generation.py --prompts strict basic --min-scores 0 0.65 --llms openai/gpt-oss-120b openai/gpt-oss-20b
Повторный запуск пропускает уже посчитанные варианты (experiments/generation_<имя>.csv).
"""

import argparse
import csv
import itertools
import json
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
for sub in ("pipeline", "tracing", "retrieval", "reranking", "generation", "embeddings", "evaluation"):
    sys.path.insert(0, str(ROOT / "src" / sub))

from eval_retrieval import load_questions  # noqa: E402
import generator  # noqa: E402
from generator import groq_chat  # noqa: E402
from rag import RAGPipeline, load_config  # noqa: E402
from reranker import Reranker  # noqa: E402

JUDGE_MODEL = "openai/gpt-oss-20b"      # отдельный дневной лимит токенов, чем у генератора
JUDGE_SYSTEM = (
    "You are a strict evaluator of a question-answering system. You get a question, a reference answer, "
    "the context passages the system saw, and the system's answer.\n"
    "Return ONLY a JSON object: {\"correct\": 0 or 1, \"faithful\": 0 or 1}.\n"
    "correct = 1 if the system answer agrees in meaning with the reference answer (extra harmless detail is fine, "
    "wrong or missing key facts is 0).\n"
    "faithful = 1 if every factual claim in the system answer is supported by the context passages, 0 otherwise."
)


def call_with_retry(llm, model, messages, tries=6):
    for i in range(tries):
        try:
            return llm(model, messages)
        except Exception as e:                      # лимиты бесплатного тарифа (429) - ждём и повторяем
            if i == tries - 1 or "дневной лимит" in str(e) or not ("429" in str(e) or "rate" in str(e).lower()):
                raise
            time.sleep(5 * 2 ** i)


def parse_judge(text: str) -> dict:
    m = re.search(r"\{.*?\}", text, re.S)
    try:
        d = json.loads(m.group(0))
        return {"correct": int(d.get("correct", 0)), "faithful": int(d.get("faithful", 0))}
    except Exception:
        return {"correct": 0, "faithful": 0, "judge_error": 1}


def judge(llm, question, reference, contexts, answer, model=JUDGE_MODEL, max_chars=3000) -> dict:
    # судья должен видеть ТОТ ЖЕ текст, что и генератор, иначе верные ответы помечаются как выдумка
    ctx = "\n\n".join(f"[{i}] {h['text'][:max_chars]}" for i, h in enumerate(contexts, 1))
    user = (f"Question: {question}\nReference answer: {reference}\n\nContext:\n{ctx}\n\n"
            f"System answer: {answer}")
    raw = call_with_retry(llm, model, [{"role": "system", "content": JUDGE_SYSTEM},
                                       {"role": "user", "content": user}])
    return parse_judge(raw)


def run_variant(pipe, questions, judge_llm=groq_chat, done=None, on_row=None, judge_model=JUDGE_MODEL):
    """done - уже посчитанные строки {id: row} (продолжение после обрыва); on_row - сохранение после каждого вопроса."""
    rows, done = [], done or {}
    for i, q in enumerate(questions, 1):
        if q["id"] in done:
            rows.append(done[q["id"]])
            continue
        t0, w0 = time.time(), generator.WAIT_TOTAL
        res = pipe.ask(q["question"])
        latency = time.time() - t0 - (generator.WAIT_TOTAL - w0)   # без ожидания лимитов Groq
        row = {"id": q["id"], "type": q["type"], "answered": int(res["answered"]),
               "latency_s": round(latency, 2), "answer": res["answer"].replace("\n", " ")[:300]}
        if q["type"] == "no_answer":
            row.update(refused_correctly=int(not res["answered"]))
        elif res["answered"]:
            row.update(judge(judge_llm, q["question"], q["expected_answer"], res["contexts"], res["answer"], judge_model))
        else:
            row.update(correct=0, faithful=1)       # отказ не выдумка, но и не верный ответ
        rows.append(row)
        if on_row:
            on_row(row)
        print(f"    {i}/{len(questions)} {q['id']} ({q['type']}) answered={row['answered']} "
              f"correct={row.get('correct', '-')} {row['latency_s']}s", flush=True)
    return rows


def rejudge(pipe, questions, rows, judge_llm=groq_chat, judge_model=JUDGE_MODEL):
    """Повторная оценка УЖЕ сгенерированных ответов (генератор не вызывается, токены тратит только судья)."""
    qmap = {q["id"]: q for q in questions}
    out = []
    for i, r in enumerate(rows, 1):
        r = dict(r)
        if r["type"] != "no_answer" and int(r["answered"]) == 1:
            q = qmap[r["id"]]
            r.update(judge(judge_llm, q["question"], q["expected_answer"], pipe.contexts(q["question"]),
                           r["answer"], judge_model))
        print(f"    rejudge {i}/{len(rows)} {r['id']} correct={r.get('correct', '-')} faithful={r.get('faithful', '-')}", flush=True)
        out.append(r)
    return out


def summarize(rows: list[dict]) -> dict:
    ans = [r for r in rows if r["type"] != "no_answer"]
    no = [r for r in rows if r["type"] == "no_answer"]
    answered = [r for r in ans if r["answered"]]
    pct = lambda a, b: round(a / b, 3) if b else ""
    return {
        "n_answerable": len(ans),
        "correct_rate": pct(sum(r["correct"] for r in ans), len(ans)),
        "faithful_rate": pct(sum(r["faithful"] for r in answered), len(answered)),
        "false_refusal_rate": pct(sum(1 for r in ans if not r["answered"]), len(ans)),
        "n_unanswerable": len(no),
        "refusal_rate": pct(sum(r["refused_correctly"] for r in no), len(no)),
        "avg_latency_s": round(sum(r["latency_s"] for r in rows) / len(rows), 2) if rows else "",
        "median_latency_s": round(sorted(r["latency_s"] for r in answered)[len(answered) // 2], 2) if answered else "",
    }


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--llms", nargs="+", default=["openai/gpt-oss-120b"])
    ap.add_argument("--prompts", nargs="+", default=["strict", "basic"])
    ap.add_argument("--top-ns", nargs="+", type=int, default=[3])
    ap.add_argument("--judge-model", default=JUDGE_MODEL)
    ap.add_argument("--rejudge", action="store_true", help="заново оценить уже готовые ответы (без вызова генератора); старый файл сохраняется как .old.csv")
    ap.add_argument("--patient", action="store_true", help="при дневном лимите Groq ждать (до часа за раз), а не останавливаться - для ночного прогона")
    ap.add_argument("--min-scores", nargs="+", type=float, default=[0.0, 0.65])
    ap.add_argument("--rerankers", nargs="+", default=["none"])
    ap.add_argument("--types", nargs="+", default=None, help="считать только вопросы этих типов, например no_answer (не требует судьи, почти не тратит токены)")
    ap.add_argument("--limit", type=int, default=None, help="взять только первые N вопросов")
    ap.add_argument("--out-dir", type=Path, default=ROOT / "experiments")
    args = ap.parse_args()
    if args.patient:
        generator.MAX_WAIT_S = 3700

    questions = load_questions(ROOT / "data" / "eval" / "questions.jsonl")
    if args.types:
        questions = [q for q in questions if q["type"] in args.types]
    if args.limit:   # берём вопросы разных типов поровну, чтобы проба была показательной
        by_type = {}
        for q in questions:
            by_type.setdefault(q["type"], []).append(q)
        questions = [q for grp in zip(*by_type.values()) for q in grp][: args.limit]

    pipe = RAGPipeline(load_config())
    summary = []
    for llm, prompt, top_n, ms, rk in itertools.product(args.llms, args.prompts, args.top_ns,
                                                         args.min_scores, args.rerankers):
        name = f"{llm.split('/')[-1]}_{prompt}_n{top_n}_s{ms}_{rk}".replace(".", "p")
        if args.types:
            name += "_only-" + "-".join(args.types)
        path = args.out_dir / f"generation_{name}.csv"
        pipe.cfg.update(llm=llm, prompt=prompt, top_n=top_n, min_score=ms, reranker=rk)
        pipe.generator.model, pipe.generator.prompt = llm, prompt
        if pipe.reranker.key != rk:
            pipe.reranker = Reranker(rk)
        if path.exists() and args.rejudge:
            print(f"[переоцениваю] {name}")
            old = list(csv.DictReader(open(path, encoding="utf-8")))
            write_csv(path.with_suffix(".old.csv"), old)
            for r in old:
                for k in ("answered", "correct", "faithful", "refused_correctly"):
                    if r.get(k, "") != "":
                        r[k] = int(r[k])
                r["latency_s"] = float(r["latency_s"])
            rows = rejudge(pipe, questions, old, groq_chat, args.judge_model)
            write_csv(path, rows)
        elif path.exists() and not args.limit:
            print(f"[уже есть] {name}")
            rows = list(csv.DictReader(open(path, encoding="utf-8")))
            for r in rows:
                for k in ("answered", "correct", "faithful", "refused_correctly"):
                    if r.get(k, "") != "":
                        r[k] = int(r[k])
                r["latency_s"] = float(r["latency_s"])
        else:
            print(f"[считаю] {name}")
            part = args.out_dir / f"generation_{name}.partial.jsonl"
            done = {}
            if part.exists() and not args.limit:
                done = {r["id"]: r for r in map(json.loads, open(part, encoding="utf-8"))}
                print(f"    продолжаю с чекпойнта: уже есть {len(done)} вопросов")

            def save_row(row, part=part):
                if not args.limit:
                    part.parent.mkdir(parents=True, exist_ok=True)
                    with open(part, "a", encoding="utf-8") as f:
                        f.write(json.dumps(row, ensure_ascii=False) + "\n")

            rows = run_variant(pipe, questions, groq_chat, done, save_row, args.judge_model)
            if not args.limit:
                write_csv(path, rows)
                part.unlink(missing_ok=True)
        s = {"variant": name, "llm": llm, "prompt": prompt, "top_n": top_n, "min_score": ms,
             "reranker": rk, **summarize(rows)}
        summary.append(s)
        print("   ", {k: s[k] for k in ("correct_rate", "faithful_rate", "false_refusal_rate",
                                         "refusal_rate", "avg_latency_s")})
    if not args.limit:
        write_csv(args.out_dir / "generation_summary.csv", summary)
        print(f"\nСохранено в {args.out_dir}")


if __name__ == "__main__":
    main()
