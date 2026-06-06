"""Streamlit UI for the dedup-agent.

Run:
    KMP_DUPLICATE_LIB_OK=TRUE OMP_NUM_THREADS=1 DEVICE=cpu \
        streamlit run app.py
"""
from __future__ import annotations

import json
import os

# macOS OpenMP workaround — must be set before any library import
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import streamlit as st
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

# ---------------------------------------------------------------------------
# Page config
# ---------------------------------------------------------------------------

st.set_page_config(
    page_title="Dedup Agent",
    page_icon="🔍",
    layout="wide",
)

# ---------------------------------------------------------------------------
# Sidebar — settings
# ---------------------------------------------------------------------------

with st.sidebar:
    st.title("⚙️ Configuración")

    api_key = st.text_input(
        "ANTHROPIC_API_KEY",
        value=os.environ.get("ANTHROPIC_API_KEY", ""),
        type="password",
        help="Necesaria para que el agente LLM funcione.",
    )
    if api_key:
        os.environ["ANTHROPIC_API_KEY"] = api_key

    model = st.selectbox(
        "Modelo LLM",
        ["claude-haiku-4-5-20251001", "claude-sonnet-4-6", "claude-opus-4-8"],
        index=0,
    )
    os.environ["ANTHROPIC_MODEL"] = model

    st.divider()
    st.subheader("🗂️ Índice")

    index_dir = st.text_input("Directorio de artifacts", value="artifacts")

    try:
        manifest_path = os.path.join(index_dir, "manifest.json")
        with open(manifest_path) as f:
            manifest = json.load(f)
        st.success(f"✅ {manifest['count']:,} funciones indexadas")
        st.caption(f"Modelo: `{manifest['model_id']}`")
    except FileNotFoundError:
        st.error("❌ artifacts/ no encontrado. Corré `pipeline/build_index.py` primero.")
        manifest = None

    st.divider()
    st.subheader("🔧 Parámetros de duplicados")
    dup_threshold = st.slider("Umbral de similitud", 0.70, 0.99, 0.85, 0.01)
    dup_k = st.slider("Vecinos (k)", 5, 50, 20)
    dup_min_tokens = st.slider("Min tokens", 10, 100, 40)

    st.divider()
    st.subheader("🔎 Parámetros de búsqueda")
    search_k = st.slider("Resultados (k)", 1, 10, 3)

    st.divider()
    if st.button("🗑️ Limpiar chat"):
        st.session_state.messages = []
        st.rerun()

    st.caption("Queries de ejemplo:")
    examples = [
        "encontrá funciones duplicadas en el repositorio",
        "¿existe una función que lea un archivo a bytes?",
        "buscá una función que ordene un array",
        "¿hay código que valide un email?",
        "encontrá redundancias con umbral 0.95",
    ]
    for ex in examples:
        if st.button(ex, key=f"ex_{ex[:20]}", use_container_width=True):
            st.session_state.pending_query = ex
            st.rerun()

# ---------------------------------------------------------------------------
# Load agent (cached so it doesn't reload on every interaction)
# ---------------------------------------------------------------------------

@st.cache_resource(show_spinner="Cargando agente y encoder…")
def _load_agent(model_name: str, idx_dir: str, threshold: float, k_dup: int,
                min_tok: int, k_search: int):
    """Build agent with current settings. Cached by all params."""
    from langchain.agents import create_agent
    from langchain_anthropic import ChatAnthropic
    from tools.langchain_tools import search_existing_function, find_duplicate_functions
    from agent.agent import SYSTEM_PROMPT

    # Patch default args on the underlying functions so sidebar params apply
    import functools
    from tools.find_duplicates import find_duplicate_clusters
    from tools.search_by_prompt import search_by_prompt

    def _find(**kw):
        kw.setdefault("threshold", threshold)
        kw.setdefault("k", k_dup)
        kw.setdefault("min_tokens", min_tok)
        kw.setdefault("index_dir", idx_dir)
        return find_duplicate_clusters(**kw)

    def _search(**kw):
        kw.setdefault("k", k_search)
        kw.setdefault("index_dir", idx_dir)
        return search_by_prompt(**kw)

    find_duplicate_functions.func = _find
    search_existing_function.func = _search

    llm = ChatAnthropic(
        model=model_name,
        api_key=os.environ.get("ANTHROPIC_API_KEY", ""),
    )
    return create_agent(llm, [search_existing_function, find_duplicate_functions],
                        system_prompt=SYSTEM_PROMPT)


# ---------------------------------------------------------------------------
# Render a tool result as a rich card
# ---------------------------------------------------------------------------

def _render_tool_result(name: str, raw: str) -> None:
    try:
        data = json.loads(raw)
    except (json.JSONDecodeError, TypeError):
        st.code(raw)
        return

    if name == "find_duplicate_functions":
        if not data:
            st.info("No se encontraron clusters duplicados con los parámetros actuales.")
            return
        st.caption(f"**{len(data)} cluster(s) encontrado(s)**")
        for i, cluster in enumerate(data[:20], 1):  # cap display at 20
            members = cluster.get("members", [])
            sim = cluster.get("mean_similarity", 0)
            size = cluster.get("size", len(members))
            label = f"Cluster {i} — {size} funciones — similitud media: {sim:.1%}"
            with st.expander(label, expanded=(i <= 3)):
                for mid in members:
                    parts = mid.split("::")
                    func_name = parts[1] if len(parts) > 1 else mid
                    file_path = parts[0] if parts else ""
                    lines = parts[2] if len(parts) > 2 else ""
                    st.markdown(f"- `{func_name}` — `{file_path}` líneas {lines}")

    elif name == "search_existing_function":
        if not data:
            st.info("No se encontraron funciones similares.")
            return
        for hit in data:
            score = hit.get("score", 0)
            color = "🟢" if score > 0.8 else "🟡" if score > 0.6 else "🔴"
            with st.expander(
                f"{color} `{hit.get('name')}` — score {score:.1%} — `{hit.get('file')}`",
                expanded=True,
            ):
                cols = st.columns(3)
                cols[0].metric("Score", f"{score:.3f}")
                cols[1].metric("Línea inicio", hit.get("start_line", "—"))
                cols[2].metric("Línea fin", hit.get("end_line", "—"))
                # Show source if available
                _show_source(hit.get("file", ""), hit.get("start_line"), hit.get("end_line"))
    else:
        st.json(data)


def _show_source(file_rel: str, start: int | None, end: int | None) -> None:
    """Try to read and display the source snippet from data/raw/."""
    if not file_rel:
        return
    raw_path = os.path.join("data", "raw", file_rel)
    try:
        with open(raw_path, encoding="utf-8", errors="replace") as f:
            lines = f.readlines()
        if start and end:
            snippet = "".join(lines[start - 1 : end])
            st.code(snippet, language="java")
    except (FileNotFoundError, OSError):
        pass  # source not available locally — silently skip


# ---------------------------------------------------------------------------
# Main chat UI
# ---------------------------------------------------------------------------

st.title("🔍 Dedup Agent")
st.caption("Encontrá funciones duplicadas o buscá si ya existe algo antes de programarlo.")

if "messages" not in st.session_state:
    st.session_state.messages = []

# Re-inject example query from sidebar buttons
pending = st.session_state.pop("pending_query", None)

# Render conversation history
for msg in st.session_state.messages:
    role = msg["role"]
    with st.chat_message(role):
        if role == "tool":
            _render_tool_result(msg.get("tool_name", ""), msg["content"])
        else:
            st.markdown(msg["content"])

# Chat input
user_input = st.chat_input("Preguntá algo…") or pending

if user_input:
    if not os.environ.get("ANTHROPIC_API_KEY"):
        st.error("Configurá la ANTHROPIC_API_KEY en el panel lateral para continuar.")
        st.stop()

    if manifest is None:
        st.error("El índice no está disponible. Corré `pipeline/build_index.py` primero.")
        st.stop()

    # Show user message
    st.session_state.messages.append({"role": "user", "content": user_input})
    with st.chat_message("user"):
        st.markdown(user_input)

    # Run agent
    with st.chat_message("assistant"):
        with st.spinner("Pensando…"):
            try:
                agent = _load_agent(
                    model, index_dir, dup_threshold, dup_k, dup_min_tokens, search_k
                )
                result = agent.invoke(
                    {"messages": [{"role": "user", "content": user_input}]}
                )
            except Exception as exc:
                st.error(f"Error del agente: {exc}")
                st.stop()

        # Process result messages
        for lc_msg in result["messages"]:
            if isinstance(lc_msg, ToolMessage):
                tool_name = getattr(lc_msg, "name", "")
                st.session_state.messages.append({
                    "role": "tool",
                    "tool_name": tool_name,
                    "content": lc_msg.content,
                })
                _render_tool_result(tool_name, lc_msg.content)

            elif isinstance(lc_msg, AIMessage) and lc_msg.content:
                st.session_state.messages.append({
                    "role": "assistant",
                    "content": lc_msg.content,
                })
                st.markdown(lc_msg.content)
