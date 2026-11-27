"""OscarChef — Streamlit demo using the v8.1 backend."""
import streamlit as st

st.set_page_config(page_title="OscarChef", page_icon="🍽️", layout="wide")

import oscarchef_backend as backend

STATUS_LABELS = {
    "PASS": "Перевірено за каталогом / таблицями",
    "NOT_APPLICABLE": "Без інструмента: достовірність не перевірено",
    "INSUFFICIENT_DATA": "Недостатньо підтверджених даних",
    "FAIL": "Результат заблоковано",
}
EXAMPLES = [
    "Що можна приготувати з курки та картоплі?",
    "Хочу щось запечене в духовці без молочних продуктів.",
    "Скільки грамів борошна в одній склянці?",
    "Чим замінити яйця у випічці?",
    "Запам'ятай, що я не їм глютен.",
    "Знайди мені рецепт на вечерю.",
    "Що приготувати з манго?",
    "Яка погода в Києві?",
]


def reset_session():
    st.session_state.messages = []  # LangChain history, including tool messages
    st.session_state.turns = []     # Only user-visible turns and their own metrics


def answer_view(answer):
    # Only formatting: no change to canonical data or warning text.
    lines = answer.splitlines()
    pending = []
    def flush():
        if pending:
            st.markdown("  \n".join(pending))
            pending.clear()
    for line in lines:
        if line == backend.WARNING:
            flush()
            st.warning(line)
        elif line.startswith("Рецепт: "):
            flush()
            st.markdown("**" + line.removeprefix("Рецепт: ") + "**")
        else:
            pending.append(line)
    flush()


def fmt(value, pattern):
    return "—" if value is None else format(value, pattern)


def show_details(log):
    validation = log.get("validation", {})
    status = validation.get("status", "UNKNOWN")
    label = STATUS_LABELS.get(status, status)
    if status == "PASS":
        st.success(label)
    elif status in ("INSUFFICIENT_DATA", "FAIL"):
        st.warning(label)
    else:
        st.caption(label)
    with st.expander("Інструменти, валідація та метрики"):
        calls = log.get("tool_calls", [])
        st.markdown("**Виклики інструментів**")
        if calls:
            for call in calls:
                st.code(call["name"], language=None)
                if call.get("origin") == "tool_invocation_guard":
                    st.caption("Резервний програмний виклик, не виклик LLM")
                st.json(call.get("args", {}))
        else:
            st.caption("Інструменти не викликалися.")
        if log.get("invocation_guard", {}).get("applied"):
            st.caption("Tool Invocation Guard: пропущений виклик виконано програмно, без повторної LLM-генерації.")
        if log.get("context_resolutions"):
            st.markdown("**Контекст: фактичні та застосовані параметри**")
            st.json(log["context_resolutions"])
        st.markdown("**Перевірки**")
        st.json(validation)
        cols = st.columns(3)
        cols[0].metric("Input tokens", fmt(log.get("input_tokens"), ",d"))
        cols[1].metric("Output tokens", fmt(log.get("output_tokens"), ",d"))
        cols[2].metric("Embedding tokens", fmt(log.get("embedding_tokens"), ",d"))
        cols = st.columns(2)
        cost = backend.calculate_cost(log)
        cols[0].metric("Оцінка вартості, USD", fmt(cost, ".6f"))
        cols[1].metric("Затримка, с", fmt(log.get("latency_s"), ".2f"))
        st.caption("Оцінка за тарифами ноутбука v8.1, без знижок на кешовані токени. Індексація враховується у виклику, якщо відбулася під час нього.")


def show_turn(turn):
    with st.chat_message("user"):
        st.markdown(turn["query"])
    with st.chat_message("assistant"):
        if turn.get("error"):
            st.error(turn["error"])
        else:
            answer_view(turn["answer"])
            show_details(turn["log"])


def submit(query):
    """No display-only turns are inserted in the model history after failed requests."""
    try:
        with backend.INVOKE_LOCK:
            messages, log = backend.invoke_with_log(
                st.session_state.messages + [{"role": "user", "content": query}]
            )
        answer = messages[-1].content
        if not isinstance(answer, str):
            raise TypeError("Expected textual answer")
        st.session_state.messages = messages
        st.session_state.turns.append({"query": query, "answer": answer, "log": log})
    except Exception as exc:
        # Never display exception bodies: they may contain secrets or request data.
        st.session_state.turns.append({"query": query, "error": (
            f"Не вдалося завершити запит ({type(exc).__name__}). "
            "Перевірте API-ключ, доступ до мережі та повторіть запит. "
            "Неуспішний запит не додано до контексту агента; витрати невідомі."
        )})


if "messages" not in st.session_state or "turns" not in st.session_state:
    reset_session()

st.title("OscarChef")
st.caption("Кулінарний AI-асистент · навчальний MVP · backend v8.1")
st.info("Пошук у каталозі з 10 рецептів, кулінарні конвертації та замінники. Контекст зберігається лише в поточній сесії. Каталог не підтверджує медичну чи дитячу безпечність.")
ready = backend.agent is not None
example = None
with st.sidebar:
    st.header("Поточна сесія")
    st.caption("API-ключ налаштовано" if ready else "API-ключ не налаштовано")
    st.button("Очистити чат і контекст", on_click=reset_session, use_container_width=True)
    rows = [t["log"] for t in st.session_state.turns if "log" in t]
    summary = backend.summarize_cost(rows)
    st.metric("Завершені запити", len(rows))
    st.metric("Оцінка витрат, USD", fmt(summary["total_usd"], ".6f"))
    st.metric("Середня затримка, с", fmt(summary["average_latency_s"], ".2f"))
    st.caption(f"Вартість розраховано для {summary['measured']} із {len(rows)} завершених запитів. Помилки та виклики без метрик не враховано.")
    st.divider()
    st.subheader("Сценарії демо")
    st.caption("Для перевірки пам'яті послідовно виберіть сценарії про глютен і вечерю.")
    for i, question in enumerate(EXAMPLES):
        if st.button(question, key=f"demo_{i}", disabled=not ready, use_container_width=True):
            example = question
    with st.expander("Векторний індекс"):
        st.caption("Постійне сховище каталогу; не містить історії чату.")
        st.code(str(backend.INDEX_PATH), language=None)
        st.caption("Файл існує" if backend.INDEX_PATH.is_file() else "Файл ще не створено")
        if backend.index_events:
            st.json(backend.index_events[-1])

if not ready:
    st.warning("Для реального запуску встановіть змінну середовища OPENAI_API_KEY перед запуском Streamlit. Див. README.md. Наявність ключа не гарантує доступ до API.")

for turn in st.session_state.turns:
    show_turn(turn)

prompt = st.chat_input("Що сьогодні приготувати?", disabled=not ready)
query = (prompt or example or "").strip()
if query and ready:
    with st.spinner("OscarChef обробляє запит і перевіряє результат…"):
        submit(query)
    st.rerun()
