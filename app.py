import streamlit as st
import os
import tempfile
import asyncio
import inngest
from dotenv import load_dotenv

from main import inngest_client, run_ingest_pdf, run_query_pdf_ai
from vector_db import QdrantStorage

load_dotenv()

# Page Configuration
st.set_page_config(
    page_title="Gemini RAG Assistant",
    page_icon="⚡",
    layout="wide",
)

# Custom CSS for Gemini-like Styling
st.markdown("""
<style>
    .main-header {
        font-size: 2.2rem;
        font-weight: 700;
        background: linear-gradient(90deg, #4285F4, #9B51E0);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0.5rem;
    }
    .sub-header {
        color: #6c757d;
        font-size: 1rem;
        margin-bottom: 2rem;
    }
    .stChatMessage {
        border-radius: 12px;
        padding: 10px;
        margin-bottom: 10px;
    }
    .source-box {
        background-color: #f8f9fa;
        border-left: 3px solid #4285F4;
        padding: 8px 12px;
        margin-top: 5px;
        font-size: 0.88rem;
        border-radius: 4px;
    }
</style>
""", unsafe_allow_html=True)

# Initialize Session States
if "messages" not in st.session_state:
    st.session_state.messages = []

if "ingested_files" not in st.session_state:
    st.session_state.ingested_files = []

from data_loader import cleanup_old_uploads

# Cleanup old uploads on app load
cleanup_old_uploads("uploads", max_age_seconds=3600)

# Helper to dispatch Inngest event safely
def dispatch_inngest_event(event_name: str, data: dict):
    try:
        asyncio.run(inngest_client.send(inngest.Event(name=event_name, data=data)))
    except Exception:
        pass # Inngest dev server may be offline during standalone execution

# Discover ingested documents dynamically from Qdrant + Session State
db_sources = QdrantStorage().list_sources()
available_sources = sorted(list(set(st.session_state.ingested_files) | set(db_sources)))

# Sidebar for PDF Ingestion & File Filtering
with st.sidebar:
    st.header("📄 Document Ingestion")
    st.write("Select PDF documents from your computer to chunk & embed into Qdrant DB.")

    uploaded_file = st.file_uploader("Browse & select a PDF", type=["pdf"])

    if uploaded_file is not None:
        file_name = uploaded_file.name
        
        if st.button("🚀 Ingest Document", use_container_width=True):
            with st.spinner("Processing & Generating Gemini Embeddings (with OCR fallback for scanned pages)..."):
                # Save uploaded file to persistent uploads directory for Streamlit and Inngest engine
                upload_dir = "uploads"
                os.makedirs(upload_dir, exist_ok=True)
                saved_path = os.path.join(upload_dir, file_name)
                with open(saved_path, "wb") as f:
                    f.write(uploaded_file.getvalue())

                try:
                    # Dispatch event to Inngest engine
                    dispatch_inngest_event("rag/ingest_pdf", {"pdf_path": saved_path, "source_id": file_name})

                    # Execute unified ingestion pipeline
                    result = run_ingest_pdf(saved_path, source_id=file_name)
                    
                    if result.ingested > 0:
                        if file_name not in st.session_state.ingested_files:
                            st.session_state.ingested_files.append(file_name)
                        st.success(f"Successfully ingested **{result.ingested} chunks** from `{file_name}`!")
                        st.rerun()
                    else:
                        st.warning(f"⚠️ No text could be extracted from `{file_name}` (0 chunks ingested). If this document is blank or unreadable, OCR may have failed or produced no text.")
                except Exception as e:
                    st.error(f"Error during ingestion: {e}")

    st.divider()
    st.subheader("📚 Ingested Documents")
    if available_sources:
        for f in available_sources:
            st.markdown(f"- ✅ `{f}`")
    else:
        st.caption("No documents ingested yet.")

    st.divider()
    st.subheader("🎯 Query Context Filter")
    selected_sources = st.multiselect(
        "Restrict retrieval to specific document(s):",
        options=available_sources,
        default=[],
        help="Select one or more documents to narrow vector search context. Leave empty to search across all documents."
    )


# Main UI Header
st.markdown('<div class="main-header">⚡ Gemini RAG Assistant</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-header">Ask questions about your ingested PDF documents with zero-latency vector retrieval</div>', unsafe_allow_html=True)

# Render Chat History
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if "sources" in message and message["sources"]:
            with st.expander("📚 View Retrieved Sources"):
                for src in message["sources"]:
                    st.markdown(f"**Source Document:** `{src}`")

# Chat Input
if prompt := st.chat_input("Ask a question about your PDF documents..."):
    # Display user message
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    # Generate Response
    with st.chat_message("assistant"):
        with st.spinner("Searching Qdrant & Generating Answer with Gemini 3.6 Flash..."):
            try:
                source_filter = selected_sources if selected_sources else None

                # Dispatch event to Inngest engine
                dispatch_inngest_event("rag/query_pdf_ai", {
                    "question": prompt,
                    "top_k": 5,
                    "source_filter": source_filter
                })

                # Execute unified query pipeline
                query_result = run_query_pdf_ai(question=prompt, top_k=5, source_filter=source_filter)
                response_text = query_result.answer
                sources = query_result.sources

                # Display Assistant Answer
                confidence_pct = query_result.confidence * 100
                label = query_result.confidence_label
                selected_k = query_result.selected_k

                if label == "High":
                    st.caption(f"🟢 **Retrieval Confidence Score: High ({confidence_pct:.1f}%)** | Adaptively selected {selected_k} chunk(s)")
                elif label == "Medium":
                    st.caption(f"🟡 **Retrieval Confidence Score: Medium ({confidence_pct:.1f}%)** | Adaptively selected {selected_k} chunk(s)")
                elif label == "Low":
                    st.caption(f"🟠 **Retrieval Confidence Score: Low ({confidence_pct:.1f}%)** | Adaptively selected {selected_k} chunk(s)")
                else:
                    st.caption(f"🔴 **Retrieval Confidence Score: Insufficient ({confidence_pct:.1f}%)** | LLM synthesis bypassed")

                exc_tampered = getattr(query_result, "excluded_tampered_count", 0)
                exc_unverifiable = getattr(query_result, "excluded_unverifiable_count", 0)
                integrity_verified = getattr(query_result, "integrity_verified", True)
                is_unverified = getattr(query_result, "is_unverified", False)
                integrity_badge = getattr(query_result, "integrity_badge", None)

                if is_unverified or integrity_badge == "UNVERIFIED_INFRASTRUCTURE_FAILURE":
                    st.warning("⚠️ **Warning: UNVERIFIED_INFRASTRUCTURE_FAILURE** — Blockchain RPC unreachable. Retrieved chunks admitted in fail-open mode without on-chain cryptographic verification.")

                if exc_tampered > 0:
                    st.caption(f"🚨 **Security Alert**: Excluded {exc_tampered} tampered chunk(s) (Text/Vector Hash Mismatch)")
                elif exc_unverifiable > 0:
                    st.caption(f"🟡 **Integrity Notice**: Excluded {exc_unverifiable} unverifiable chunk(s) (Ganache Unreachable)")
                elif is_unverified:
                    st.caption("⚠️ **On-Chain Integrity**: Unverified (Infrastructure Failure)")
                elif integrity_verified:
                    st.caption("🟢 **On-Chain Integrity**: Verified on Ganache blockchain (0 tampered chunks)")

                st.markdown(response_text)
                
                if sources:
                    with st.expander("📚 View Retrieved Sources"):
                        for src in sources:
                            st.markdown(f"**Source Document:** `{src}`")

                # Save assistant message to history
                st.session_state.messages.append({
                    "role": "assistant",
                    "content": response_text,
                    "sources": sources
                })

            except Exception as e:
                st.error(f"Error generating answer: {e}")
