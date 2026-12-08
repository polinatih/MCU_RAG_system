"""
Веб-интерфейс RAG-системы по MCU.  Запуск:  pixi run ui
Вопрос -> ответ + источники; в боковой панели можно менять параметры pipeline.
"""

import streamlit as st

import backend

st.set_page_config(page_title="MCU RAG", page_icon="🎬", layout="wide")


@st.cache_resource(show_spinner="Загружаю модели...")
def get_pipeline():
    return backend.build_pipeline()


pipe = get_pipeline()
cfg = pipe.cfg

with st.sidebar:
    st.header("Параметры")
    st.caption(f"Нарезка: {cfg['chunking']} · Embeddings: {cfg['embedding']}")
    top_k = st.slider("Сколько chunks искать (Top-K)", 3, 30, int(cfg["top_k_retrieve"]))
    top_n = st.slider("Сколько отдать в LLM", 1, 10, int(cfg["top_n"]))
    min_score = st.slider("Порог похожести", 0.0, 1.0, float(cfg["min_score"]), 0.01)
    reranker_key = st.selectbox("Reranker", ["none", "cross-minilm"],
                                index=["none", "cross-minilm"].index(cfg["reranker"]))
    llm = st.selectbox("LLM (Groq)", ["openai/gpt-oss-120b", "openai/gpt-oss-20b", "qwen/qwen3.8-27b"],
                       index=0)

st.title("🎬 Вопросы по Marvel Cinematic Universe")
st.caption("Ответ строится только по статьям английской Wikipedia из базы знаний.")

question = st.text_input("Ваш вопрос (по-английски)", placeholder="Who directed Iron Man?")

if st.button("Спросить", type="primary") and question.strip():
    backend.apply_settings(pipe, top_k, top_n, min_score, reranker_key, llm)
    try:
        with st.spinner("Ищу и генерирую ответ..."):
            res = pipe.ask(question.strip())
    except Exception as e:                      # например, не задан GROQ_API_KEY
        st.error(f"Ошибка: {e}")
        st.stop()

    if res["answered"]:
        st.subheader("Ответ")
        st.write(res["answer"])
    else:
        st.warning(res["answer"])

    if res["sources"]:
        st.subheader("Источники")
        for s in res["sources"]:
            st.markdown(f"- [{s['title']}]({s['url']})")

    with st.expander(f"Найденные фрагменты ({len(res['contexts'])} отправлено в LLM)"):
        for h in res["contexts"]:
            st.markdown(f"**{h['rank']}. {h['article_title']}** "
                        f"{('· ' + h['section']) if h['section'] else ''} "
                        f"· похожесть {h['score']:.3f} · rerank {h['rerank_score']:.3f}")
            st.text(h["text"][:700])
