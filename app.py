from pathlib import Path
import re
import streamlit as st
from agent.rag_agent import TenbitflowAgent, get_available_modules
from config import ADMIN_PIN, DOCUMENTS_DIR, EMBEDDING_MODEL, EXTERNAL_API_ENABLED, OLLAMA_MODEL
from ingestion.ingest import SUPPORTED_EXTENSIONS, ingest_documents

st.set_page_config(
    page_title="Tenbitflow Assistant",
    page_icon="💬",
    layout="wide",
)

SLEEK_CSS = """
<style>
.block-container {
    padding-top: 2rem;
    padding-bottom: 2rem;
    max-width: 1050px;
}

.app-header {
    border-bottom: 1px solid rgba(148, 163, 184, 0.16);
    padding-bottom: 0.9rem;
    margin-bottom: 1.2rem;
}

.app-title {
    font-size: 1.5rem;
    font-weight: 600;
    color: #F8FAFC;
    margin: 0;
}

.app-meta {
    font-size: 0.8rem;
    color: #94A3B8;
    margin-top: 0.35rem;
}

[data-testid="stChatMessage"] {
    background: rgba(19, 26, 38, 0.72);
    border: 1px solid rgba(148, 163, 184, 0.12);
    border-radius: 10px;
    padding: 0.7rem 1rem;
}

.meta-tag {
    display: inline-block;
    font-size: 0.72rem;
    color: #94A3B8;
    background: rgba(30, 41, 59, 0.65);
    border: 1px solid rgba(148, 163, 184, 0.14);
    border-radius: 6px;
    padding: 0.12rem 0.5rem;
    margin-right: 0.35rem;
    margin-top: 0.35rem;
}
</style>
"""

SAMPLE_QUESTIONS = [
    "What products do you have?",
    "What are the stages in Payroll?",
    "How do I reject a request in Approvals Centre?",
]


@st.cache_resource
def load_agent() -> TenbitflowAgent:
    return TenbitflowAgent(top_k=4, max_distance=1.45)


def render_meta(meta: dict | None) -> None:
    if not meta:
        return
    st.markdown(
        f'<span class="meta-tag">Module: {meta.get("module_used", "All Modules")}</span>',
        unsafe_allow_html=True,
    )


def sanitize_filename(original_name: str, ext: str) -> str:
    stem = re.sub(r"[^a-zA-Z0-9_-]+", "_", original_name.strip().lower()).strip("_")
    clean_ext = ext.lower() if ext.lower() in SUPPORTED_EXTENSIONS else ".md"
    return f"{stem or 'new_product'}{clean_ext}"


def list_kb_files() -> list[Path]:
    if not DOCUMENTS_DIR.exists():
        return []
    return sorted(
        p for p in DOCUMENTS_DIR.iterdir()
        if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS
    )


def main() -> None:
    st.markdown(SLEEK_CSS, unsafe_allow_html=True)
    agent = load_agent()

    ext_badge = " · External API fallback enabled" if EXTERNAL_API_ENABLED else ""
    st.markdown(
        f"""
        <div class="app-header">
            <div class="app-title">Tenbitflow Product Assistant</div>
            <div class="app-meta">
                Powered by <code>{OLLAMA_MODEL}</code> · <code>{EMBEDDING_MODEL}</code>{ext_badge}
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    with st.sidebar:
        st.subheader("Module Filter")
        selected_module = st.selectbox(
            "Select Module",
            options=get_available_modules(),
            index=0,
            help="Choose 'All Modules' to search across the entire Tenbitflow suite.",
        )
        show_meta = st.checkbox("Show active module tag", value=True)

        if st.button("Clear Chat", use_container_width=True):
            st.session_state.messages = []
            st.rerun()

        st.divider()
        with st.expander("Admin: Manage Knowledge Base"):
            pin = st.text_input("Admin PIN", type="password", placeholder="Enter PIN")
            if pin == ADMIN_PIN:
                st.caption("Upload or overwrite `.md`, `.txt`, or `.pdf` files in the knowledge base.")
                with st.form("product_upload_form", clear_on_submit=True):
                    uploaded_files = st.file_uploader(
                        "Upload / Update Document",
                        type=["md", "txt", "pdf"],
                        accept_multiple_files=True,
                    )
                    submitted = st.form_submit_button("Save & Sync Bot", use_container_width=True)

                if submitted:
                    if not uploaded_files:
                        st.warning("Select at least one .md, .txt, or .pdf file first.")
                    else:
                        DOCUMENTS_DIR.mkdir(parents=True, exist_ok=True)
                        for up in uploaded_files:
                            raw_name = Path(up.name)
                            target_path = DOCUMENTS_DIR / sanitize_filename(raw_name.stem, raw_name.suffix)
                            target_path.write_bytes(up.getvalue())

                        with st.spinner("Syncing knowledge base..."):
                            total = ingest_documents()
                            st.cache_resource.clear()

                        st.success(f"Synced {len(uploaded_files)} file(s). Total indexed chunks: {total}.")
                        st.rerun()

                st.divider()
                kb_files = list_kb_files()
                if kb_files:
                    file_to_delete = st.selectbox(
                        "Delete Document",
                        options=[f.name for f in kb_files],
                        key="kb_delete_select",
                    )
                    confirm_delete = st.checkbox("Confirm file deletion", key="kb_delete_confirm")
                    if st.button("Delete Selected File", use_container_width=True):
                        if not confirm_delete:
                            st.warning("Check 'Confirm file deletion' first.")
                        else:
                            target = DOCUMENTS_DIR / file_to_delete
                            if target.exists():
                                target.unlink()
                            with st.spinner("Re-indexing knowledge base after deletion..."):
                                total = ingest_documents()
                                st.cache_resource.clear()
                            st.success(f"Deleted '{file_to_delete}'. Total indexed chunks: {total}.")
                            st.rerun()
                else:
                    st.caption("No documents currently in knowledge base.")
            elif pin:
                st.error("Invalid Admin PIN.")

    if "messages" not in st.session_state:
        st.session_state.messages = [
            {
                "role": "assistant",
                "content": "Ask me anything about Tenbitflow modules, screens, or workflows.",
                "meta": None,
            }
        ]

    if len(st.session_state.messages) == 1:
        cols = st.columns(len(SAMPLE_QUESTIONS))
        for col, q in zip(cols, SAMPLE_QUESTIONS):
            if col.button(q, use_container_width=True):
                st.session_state.queued_prompt = q
                st.rerun()

    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg["role"] == "assistant" and show_meta:
                render_meta(msg.get("meta"))

    prompt = st.chat_input("Ask a question about Tenbitflow...")
    if not prompt and "queued_prompt" in st.session_state:
        prompt = st.session_state.pop("queued_prompt")

    if prompt:
        st.session_state.messages.append({"role": "user", "content": prompt, "meta": None})
        with st.chat_message("user"):
            st.markdown(prompt)

        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                result = agent.run(prompt, selected_module=selected_module)

            st.markdown(result["answer"])
            meta = {
                "route": result["route"],
                "module_used": result["module_used"],
            }
            if show_meta:
                render_meta(meta)

        st.session_state.messages.append(
            {
                "role": "assistant",
                "content": result["answer"],
                "meta": meta,
            }
        )


if __name__ == "__main__":
    main()