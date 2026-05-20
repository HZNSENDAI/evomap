"""
evomap debug UI — Streamlit frontend for testing LLM providers and the extraction pipeline.

Run:
    streamlit run evomap/ui/app.py --server.address=0.0.0.0 --server.port=8501

Tabs:
  💬 Chat       — stream chat with any configured provider
  🔬 Extraction — test entity extraction pipeline with different models
  ⚙️  Config    — view current provider config and connectivity status
"""

from __future__ import annotations

import asyncio
import json
import os
import socket
import time
from pathlib import Path
from typing import Generator, Iterator

import streamlit as st
from dotenv import load_dotenv

load_dotenv(Path(__file__).parent.parent.parent / ".env")

# ── Page config ───────────────────────────────────────────────────────────────

st.set_page_config(
    page_title="evomap",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
    .stTabs [data-baseweb="tab-list"] { gap: 16px; }
    .metric-box { background:#1e1e2e; border-radius:8px; padding:12px; margin:4px 0; }
</style>
""", unsafe_allow_html=True)


# ── Helpers ───────────────────────────────────────────────────────────────────

def get_local_ip() -> str:
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(("8.8.8.8", 80))
            return s.getsockname()[0]
    except Exception:
        return "127.0.0.1"


def _get_openai_client(base_url: str, api_key: str):
    from openai import OpenAI
    return OpenAI(base_url=base_url, api_key=api_key)


def _get_anthropic_client():
    from anthropic import Anthropic
    return Anthropic()


def stream_response(
    backend: str,
    model: str,
    messages: list[dict],
    max_tokens: int,
    temperature: float,
    ollama_url: str,
    json_mode: bool = False,
) -> Generator[str, None, None]:
    """Unified streaming generator for all backends."""
    if backend == "anthropic":
        client = _get_anthropic_client()
        with client.messages.stream(
            model=model,
            messages=messages,
            max_tokens=max_tokens,
        ) as stream:
            for text in stream.text_stream:
                yield text

    elif backend == "ollama":
        client = _get_openai_client(
            base_url=f"{ollama_url.rstrip('/')}/v1",
            api_key="ollama",
        )
        kwargs: dict = dict(
            model=model,
            messages=messages,
            max_tokens=max_tokens,
            temperature=temperature,
            stream=True,
        )
        if json_mode:
            kwargs["response_format"] = {"type": "json_object"}
        for chunk in client.chat.completions.create(**kwargs):
            delta = chunk.choices[0].delta.content
            if delta:
                yield delta

    elif backend == "deepseek":
        client = _get_openai_client(
            base_url="https://api.deepseek.com/v1",
            api_key=os.environ.get("DEEPSEEK_API_KEY", ""),
        )
        for chunk in client.chat.completions.create(
            model=model,
            messages=messages,
            max_tokens=max_tokens,
            temperature=temperature,
            stream=True,
        ):
            delta = chunk.choices[0].delta.content
            if delta:
                yield delta


def call_once(
    backend: str,
    model: str,
    messages: list[dict],
    max_tokens: int,
    temperature: float,
    ollama_url: str,
    json_mode: bool = False,
) -> dict:
    """Non-streaming call — returns {text, latency, error}."""
    t0 = time.time()
    try:
        text = "".join(stream_response(
            backend, model, messages, max_tokens, temperature, ollama_url, json_mode
        ))
        return {"text": text, "latency": time.time() - t0, "error": None}
    except Exception as e:
        return {"text": None, "latency": time.time() - t0, "error": str(e)}


def run_async(coro):
    """Run an async coroutine from synchronous Streamlit context."""
    try:
        return asyncio.run(coro)
    except RuntimeError:
        loop = asyncio.new_event_loop()
        try:
            return loop.run_until_complete(coro)
        finally:
            loop.close()


# ── Sidebar ───────────────────────────────────────────────────────────────────

with st.sidebar:
    st.title("🧠 evomap")

    local_ip = get_local_ip()
    st.caption(f"LAN: `http://{local_ip}:8501`")
    st.divider()

    st.subheader("Provider")
    backend = st.selectbox(
        "Backend",
        ["ollama", "anthropic", "deepseek"],
        index=0,
        key="backend",
    )

    if backend == "ollama":
        ollama_url = st.text_input(
            "Ollama URL",
            value=os.getenv("OLLAMA_URL", "http://localhost:11434"),
        )
        model = st.text_input(
            "Model",
            value=os.getenv("EXTRACTION_LLM_MODEL", "gemma4:31b"),
            help="Run: ollama list  to see available models",
        )
    elif backend == "anthropic":
        ollama_url = ""
        model = st.selectbox("Model", [
            "claude-sonnet-4-6",
            "claude-haiku-4-5-20251001",
            "claude-opus-4-7",
        ])
        key_ok = bool(os.getenv("ANTHROPIC_API_KEY"))
        st.caption("✓ API key set" if key_ok else "⚠ ANTHROPIC_API_KEY missing")
    elif backend == "deepseek":
        ollama_url = ""
        model = st.selectbox("Model", ["deepseek-chat", "deepseek-reasoner"])
        key_ok = bool(os.getenv("DEEPSEEK_API_KEY"))
        st.caption("✓ API key set" if key_ok else "⚠ DEEPSEEK_API_KEY missing")

    st.divider()
    st.subheader("Parameters")
    max_tokens = st.slider("Max tokens", 128, 4096, 1024, step=128)
    temperature = st.slider("Temperature", 0.0, 1.0, 0.0, step=0.05)

    st.divider()
    if st.button("🔌 Test connection", use_container_width=True):
        with st.spinner("Pinging model…"):
            result = call_once(
                backend, model,
                [{"role": "user", "content": 'Reply with exactly: {"ok": true}'}],
                max_tokens=32, temperature=0.0,
                ollama_url=ollama_url or "",
            )
        if result["error"]:
            st.error(f"✗ {result['error']}")
        else:
            st.success(f"✓ {result['latency']:.2f}s — {model}")


# ── Tabs ──────────────────────────────────────────────────────────────────────

tab_chat, tab_extract, tab_config = st.tabs(["💬 Chat", "🔬 Extraction", "⚙️ Config"])


# ────────────────────────────────────────────────────────────────────────────
# Tab 1 — Chat
# ────────────────────────────────────────────────────────────────────────────

with tab_chat:
    col_main, col_meta = st.columns([3, 1])

    with col_meta:
        st.caption("Session")
        system_prompt = st.text_area(
            "System prompt",
            value="You are a helpful assistant.",
            height=100,
        )
        if st.button("🗑 Clear history", use_container_width=True):
            st.session_state.messages = []
            st.rerun()

    with col_main:
        if "messages" not in st.session_state:
            st.session_state.messages: list[dict] = []

        # Render history
        for msg in st.session_state.messages:
            with st.chat_message(msg["role"]):
                st.markdown(msg["content"])
                if "latency" in msg:
                    st.caption(f"⏱ {msg['latency']:.2f}s · {msg.get('model', '')}")

        # New input
        if prompt := st.chat_input("Message…"):
            st.session_state.messages.append({"role": "user", "content": prompt})
            with st.chat_message("user"):
                st.markdown(prompt)

            api_messages = []
            if system_prompt:
                if backend == "anthropic":
                    # Anthropic uses system as a top-level param; pass via user for simplicity here
                    api_messages = [{"role": "user", "content": f"[System: {system_prompt}]\n\n{prompt}"}]
                else:
                    api_messages = [
                        {"role": "system", "content": system_prompt},
                        *[m for m in st.session_state.messages[:-1]],
                        {"role": "user", "content": prompt},
                    ]
            else:
                api_messages = [m for m in st.session_state.messages]

            t0 = time.time()
            with st.chat_message("assistant"):
                try:
                    response_text = st.write_stream(
                        stream_response(
                            backend, model, api_messages,
                            max_tokens, temperature,
                            ollama_url=ollama_url or "",
                        )
                    )
                    latency = time.time() - t0
                    st.caption(f"⏱ {latency:.2f}s · {backend}/{model}")
                    st.session_state.messages.append({
                        "role": "assistant",
                        "content": response_text,
                        "latency": latency,
                        "model": f"{backend}/{model}",
                    })
                except Exception as e:
                    st.error(f"Error: {e}")


# ────────────────────────────────────────────────────────────────────────────
# Tab 2 — Extraction debug
# ────────────────────────────────────────────────────────────────────────────

with tab_extract:
    st.subheader("Entity extraction pipeline")
    st.caption(
        "Runs the evomap two-pass extractor: spaCy (pass 1) + LLM (pass 2). "
        "Uses the provider selected in the sidebar."
    )

    col_in, col_out = st.columns([1, 1])

    with col_in:
        sample_texts = {
            "Custom": "",
            "GraphRAG abstract": (
                "GraphRAG is a structured, hierarchical approach to Retrieval-Augmented Generation (RAG), "
                "as opposed to naive semantic-search approaches using plain text snippets. "
                "The GraphRAG process involves extracting a knowledge graph out of raw text, "
                "building a community hierarchy, generating summaries for these communities, "
                "and then leveraging these structures when performing RAG-based tasks. "
                "Microsoft Research released GraphRAG, implemented in Python using NetworkX and Neo4j."
            ),
            "Attention paper": (
                "We propose a new simple network architecture, the Transformer, based solely on "
                "attention mechanisms, dispensing with recurrence and convolutions entirely. "
                "Experiments on two machine translation tasks show these models to be superior "
                "in quality while being more parallelizable and requiring significantly less time to train. "
                "Our model achieves 28.4 BLEU on the WMT 2014 English-to-German translation task, "
                "improving over the existing best results, including ensembles, by over 2 BLEU. "
                "Authors: Ashish Vaswani, Noam Shazeer, Niki Parmar, Jakob Uszkoreit (Google Brain)."
            ),
        }
        sample = st.selectbox("Sample text", list(sample_texts.keys()))
        text_input = st.text_area(
            "Input text",
            value=sample_texts[sample],
            height=220,
            placeholder="Paste any text here…",
        )

        col_a, col_b = st.columns(2)
        with col_a:
            use_spacy = st.checkbox("spaCy pass 1", value=True)
        with col_b:
            use_llm_pass = st.checkbox("LLM pass 2", value=True)

        run_btn = st.button("▶ Run extraction", type="primary", use_container_width=True)

    with col_out:
        if run_btn and text_input.strip():
            with st.spinner(f"Extracting with {backend}/{model}…"):
                t0 = time.time()

                # Build a provider matching sidebar selection
                try:
                    if backend == "ollama":
                        from evomap.llm.providers import OpenAICompatProvider
                        llm = OpenAICompatProvider(
                            model=model,
                            base_url=f"{ollama_url.rstrip('/')}/v1",
                            api_key="ollama",
                            json_mode=True,
                        )
                    elif backend == "anthropic":
                        from evomap.llm.providers import AnthropicProvider
                        llm = AnthropicProvider(model=model)
                    elif backend == "deepseek":
                        from evomap.llm.providers import OpenAICompatProvider
                        llm = OpenAICompatProvider(
                            model=model,
                            base_url="https://api.deepseek.com/v1",
                            api_key=os.environ.get("DEEPSEEK_API_KEY", ""),
                            json_mode=True,
                        )

                    from evomap.extraction.entities import EntityExtractor
                    extractor = EntityExtractor(llm=llm)
                    entities = run_async(
                        extractor.extract(
                            text_input,
                            source_id="ui_debug",
                            use_llm=use_llm_pass,
                        )
                    )
                    # Zero out spaCy results if unchecked
                    if not use_spacy:
                        entities = [e for e in entities if e.confidence < 0.9]

                    elapsed = time.time() - t0

                    st.success(f"✓ {len(entities)} entities in {elapsed:.2f}s")

                    if entities:
                        import pandas as pd
                        df = pd.DataFrame([{
                            "Name": e.name,
                            "Type": e.entity_type.value,
                            "Confidence": f"{e.confidence:.2f}",
                            "Description": (e.description[:80] + "…") if len(e.description) > 80 else e.description,
                        } for e in entities])
                        st.dataframe(df, use_container_width=True, hide_index=True)

                        with st.expander("Raw JSON"):
                            st.json([{
                                "id": str(e.id),
                                "name": e.name,
                                "canonical_name": e.canonical_name,
                                "entity_type": e.entity_type.value,
                                "description": e.description,
                                "confidence": e.confidence,
                                "source_ids": e.source_ids,
                            } for e in entities])
                    else:
                        st.warning("No entities extracted.")

                except Exception as exc:
                    st.error(f"Extraction error: {exc}")
                    import traceback
                    st.code(traceback.format_exc())

        elif run_btn:
            st.warning("Enter some text first.")
        else:
            st.info("Configure a provider in the sidebar and click **Run extraction**.")


# ────────────────────────────────────────────────────────────────────────────
# Tab 3 — Config
# ────────────────────────────────────────────────────────────────────────────

with tab_config:
    st.subheader("Environment & provider status")

    env_vars = [
        ("EXTRACTION_LLM_BACKEND", "ollama"),
        ("EXTRACTION_LLM_MODEL", "gemma3:27b"),
        ("SYNTHESIS_LLM_BACKEND", "deepseek"),
        ("SYNTHESIS_LLM_MODEL", "deepseek-chat"),
        ("INSIGHT_LLM_BACKEND", "anthropic"),
        ("INSIGHT_LLM_MODEL", "claude-sonnet-4-6"),
        ("OLLAMA_URL", "http://localhost:11434/v1"),
        ("NEO4J_URI", "bolt://localhost:7687"),
        ("QDRANT_URL", "http://localhost:6333"),
        ("ANTHROPIC_API_KEY", ""),
        ("DEEPSEEK_API_KEY", ""),
        ("EMBED_MODEL", "BAAI/bge-m3"),
    ]

    import pandas as pd
    rows = []
    for key, default in env_vars:
        val = os.getenv(key, "")
        if "KEY" in key and val:
            display = val[:8] + "…" + val[-4:]
        else:
            display = val or f"(default: {default})"
        rows.append({"Variable": key, "Value": display, "Set": "✓" if val else "–"})

    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

    st.divider()
    st.subheader("Quick connectivity checks")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown("**Ollama**")
        if st.button("Ping Ollama", use_container_width=True):
            url = os.getenv("OLLAMA_URL", "http://localhost:11434")
            try:
                import httpx
                r = httpx.get(f"{url.rstrip('/v1').rstrip('/')}/api/tags", timeout=3)
                models = [m["name"] for m in r.json().get("models", [])]
                st.success(f"✓ {len(models)} models")
                st.caption("\n".join(models[:8]))
            except Exception as e:
                st.error(f"✗ {e}")

    with col2:
        st.markdown("**Qdrant**")
        if st.button("Ping Qdrant", use_container_width=True):
            url = os.getenv("QDRANT_URL", "http://localhost:6333")
            try:
                import httpx
                r = httpx.get(f"{url}/collections", timeout=3)
                cols = [c["name"] for c in r.json()["result"]["collections"]]
                st.success(f"✓ {len(cols)} collections")
                st.caption("\n".join(cols) or "(empty)")
            except Exception as e:
                st.error(f"✗ {e}")

    with col3:
        st.markdown("**Neo4j**")
        if st.button("Ping Neo4j", use_container_width=True):
            try:
                from neo4j import GraphDatabase
                uri = os.getenv("NEO4J_URI", "bolt://localhost:7687")
                user = os.getenv("NEO4J_USER", "neo4j")
                pw = os.getenv("NEO4J_PASSWORD", "")
                with GraphDatabase.driver(uri, auth=(user, pw)) as d:
                    d.verify_connectivity()
                st.success("✓ Connected")
            except Exception as e:
                st.error(f"✗ {e}")
