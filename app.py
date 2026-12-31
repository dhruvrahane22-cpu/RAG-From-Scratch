import sys
from pathlib import Path

import streamlit as st


# ==================================================
# 1. PROJECT CONFIGURATION
# ==================================================

ROOT = Path(__file__).resolve().parent
SRC_DIR = ROOT / "src"
sys.path.insert(0, str(SRC_DIR))

from document_loader import load_uploaded_pdf
from text_chunker import create_document_chunks
from embeddings import generate_embeddings
from vector_store import (
    load_embedding_model,
    load_reranker_model,
    search_documents,
)
from generator import generate_answer, resolve_follow_up_question

DEFAULT_SIMILARITY = 0.25
DEFAULT_TOP_K = 3


# ==================================================
# 2. PAGE CONFIGURATION
# ==================================================

st.set_page_config(
    page_title="RAG Document Assistant",
    page_icon="📘",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ==================================================
# 3. BLUE THEME + HEADER + CHAT INPUT STYLING
# ==================================================

st.markdown(
    """
    <style>

    :root {
        color-scheme: dark;
    }

    /* Main application background */
    .stApp,
    [data-testid="stAppViewContainer"],
    [data-testid="stMain"],
    main {
        background: linear-gradient(
            135deg,
            #071426 0%,
            #0b1d36 55%,
            #102b4b 100%
        ) !important;
        color: #e8f1ff;
    }

    /* Remove black Streamlit header */
    header[data-testid="stHeader"],
    .stAppHeader,
    [data-testid="stToolbar"] {
        background: transparent !important;
        box-shadow: none !important;
    }

    [data-testid="stDecoration"] {
        display: none !important;
    }

    header[data-testid="stHeader"] button,
    header[data-testid="stHeader"] svg {
        color: #d5eaff !important;
        fill: #d5eaff;
    }

    /* Main layout */
    .block-container {
        max-width: 1250px;
        padding-top: 2rem;
        padding-bottom: 5rem;
    }

    /* Sidebar */
    [data-testid="stSidebar"] {
        background: linear-gradient(
            180deg,
            #0c1b31,
            #102746
        ) !important;
        border-right: 1px solid #24476d;
    }

    /* Headings and text */
    h1, h2, h3 {
        color: #f1f7ff !important;
        letter-spacing: -0.4px;
    }

    p, label, li {
        color: #d4e2f5;
    }

    /* Hero section */
    .hero-card {
        background: linear-gradient(
            120deg,
            #123b69,
            #15558d 55%,
            #153d70
        );
        border: 1px solid #3677b3;
        border-radius: 18px;
        padding: 30px;
        margin-bottom: 24px;
        box-shadow: 0 10px 30px rgba(0, 0, 0, 0.18);
    }

    .hero-label {
        color: #9dd5ff;
        font-size: 12px;
        font-weight: 750;
        letter-spacing: 2px;
        margin-bottom: 12px;
    }

    .hero-title {
        color: #ffffff;
        font-size: 34px;
        font-weight: 750;
        line-height: 1.3;
        margin-bottom: 10px;
    }

    .hero-description {
        color: #d5eaff;
        font-size: 15px;
        line-height: 1.7;
        margin-bottom: 0;
    }

    /* Metric cards */
    [data-testid="stMetric"] {
        background: rgba(19, 48, 79, 0.9);
        border: 1px solid #2b527a;
        border-radius: 14px;
        padding: 16px;
    }

    [data-testid="stMetricLabel"] {
        color: #a9c9e9 !important;
    }

    [data-testid="stMetricValue"] {
        color: #ffffff !important;
    }

    /* General buttons */
    .stButton > button {
        background: #155fa3;
        color: #ffffff;
        border: 1px solid #3888cb;
        border-radius: 10px;
        min-height: 42px;
        font-weight: 600;
        transition: 0.2s ease;
    }

    .stButton > button:hover {
        background: #237fc9;
        border-color: #82c8ff;
        color: #ffffff;
    }

    .stButton > button:disabled {
        background: #263d57;
        color: #92a8bf;
        border-color: #344b64;
    }

    button[kind="primary"] {
        background: #1976c9 !important;
        border-color: #55a9f0 !important;
        color: #ffffff !important;
    }

    /* Chat messages */
    [data-testid="stChatMessage"] {
        background: rgba(16, 39, 66, 0.9);
        border: 1px solid #2b527a;
        border-radius: 15px;
        padding: 17px;
        margin-bottom: 14px;
    }

    /* ==========================================
       CHAT INPUT AND BOTTOM COMPOSER
       ========================================== */

    /* Fixed bottom area behind the input */
    [data-testid="stBottom"],
    [data-testid="stBottom"] > div {
        background: linear-gradient(
            180deg,
            rgba(7, 20, 38, 0),
            #0b1d36 38%
        ) !important;
        border-top: none !important;
        box-shadow: none !important;
    }

    /* Chat input outer container */
    [data-testid="stChatInput"] {
        background: #102947 !important;
        border: 1px solid #3977ad !important;
        border-radius: 15px !important;
        box-shadow: 0 0 12px rgba(33, 120, 190, 0.12) !important;
        overflow: hidden;
    }

    /* Inner Streamlit and BaseWeb containers */
    [data-testid="stChatInput"] > div,
    [data-testid="stChatInput"] [data-baseweb="textarea"],
    [data-testid="stChatInput"] [data-baseweb="textarea"] > div {
        background: #102947 !important;
        border: none !important;
        border-radius: 15px !important;
        box-shadow: none !important;
    }

    /* Actual question input */
    [data-testid="stChatInput"] textarea {
        background: transparent !important;
        color: #e8f1ff !important;
        -webkit-text-fill-color: #e8f1ff !important;
        caret-color: #64b5f6 !important;
        border: none !important;
        box-shadow: none !important;
    }

    /* Placeholder */
    [data-testid="stChatInput"] textarea::placeholder {
        color: #9bb8d5 !important;
        -webkit-text-fill-color: #9bb8d5 !important;
        opacity: 1 !important;
    }

    /* Blue focus effect */
    [data-testid="stChatInput"]:focus-within {
        border: 1px solid #55a9f0 !important;
        box-shadow: 0 0 0 2px rgba(66, 165, 245, 0.18) !important;
    }

    /* Send button */
    [data-testid="stChatInput"] button,
    [data-testid="stChatInputSubmitButton"] {
        background: #155fa3 !important;
        color: #ffffff !important;
        border: 1px solid #3888cb !important;
        border-radius: 10px !important;
    }

    [data-testid="stChatInput"] button:hover,
    [data-testid="stChatInputSubmitButton"]:hover {
        background: #237fc9 !important;
        border-color: #82c8ff !important;
    }

    /* Send button icon */
    [data-testid="stChatInput"] button svg,
    [data-testid="stChatInputSubmitButton"] svg {
        color: #ffffff !important;
        fill: #ffffff !important;
    }

    /* PDF uploader */
    [data-testid="stFileUploader"] {
        background: rgba(17, 43, 72, 0.65);
        border: 1px dashed #4b91c8;
        border-radius: 13px;
        padding: 8px;
    }

    /* Sliders */
    [data-testid="stSlider"] [role="slider"] {
        background: #42a5f5;
    }

    /* Expanders */
    [data-testid="stExpander"] {
        background: rgba(17, 43, 72, 0.65);
        border: 1px solid #315d86;
        border-radius: 12px;
    }

    /* Alerts */
    [data-testid="stAlert"] {
        border-radius: 12px;
    }

    /* Blue processing spinner */
    [data-testid="stSpinner"] {
        background: rgba(18, 54, 88, 0.96) !important;
        border: 1px solid #3977ad !important;
        border-radius: 12px !important;
        padding: 10px 14px !important;
        color: #e8f1ff !important;
    }

    [data-testid="stSpinner"] p {
        color: #e8f1ff !important;
    }

    [data-testid="stSpinner"] svg {
        color: #64b5f6 !important;
        fill: #64b5f6 !important;
    }

    /* Sidebar text */
    .sidebar-title {
        color: #ffffff;
        font-size: 22px;
        font-weight: 750;
    }

    .sidebar-subtitle {
        color: #9fc4e7;
        font-size: 11px;
        letter-spacing: 1.5px;
    }

    .section-label {
        color: #d9ebff;
        font-size: 14px;
        font-weight: 700;
        margin-top: 10px;
        margin-bottom: 10px;
    }

    hr {
        border-color: #294b6d !important;
    }

    </style>
    """,
    unsafe_allow_html=True,
)


# ==================================================
# 4. SESSION STATE
# ==================================================

if "chat_history" not in st.session_state:
    st.session_state["chat_history"] = []

if "rag_data" not in st.session_state:
    st.session_state["rag_data"] = None

if "processing_message" not in st.session_state:
    st.session_state["processing_message"] = None


# ==================================================
# 5. EMBEDDING AND RERANKER MODELS
# ==================================================

# show_spinner=False prevents Streamlit from displaying
# its default black "Running function()" cache message.
# The models are still cached in memory after first loading.

@st.cache_resource(show_spinner=False)
def get_embedding_model():
    return load_embedding_model()


@st.cache_resource(show_spinner=False)
def get_reranker_model():
    return load_reranker_model()


# ==================================================
# 6. PDF EXTRACTION
# ==================================================

def extract_uploaded_pdfs(uploaded_files):

    pages = []
    processed_files = []
    errors = []

    for uploaded_file in uploaded_files:

        try:
            extracted_pages = load_uploaded_pdf(
                uploaded_file.getvalue(),
                uploaded_file.name,
            )

            if extracted_pages:
                pages.extend(extracted_pages)

                processed_files.append({
                    "name": uploaded_file.name,
                    "pages": len(extracted_pages),
                    "size": len(uploaded_file.getvalue()),
                })

            else:
                errors.append(
                    f"{uploaded_file.name}: No extractable text found."
                )

        except Exception as error:
            errors.append(
                f"{uploaded_file.name}: {error}"
            )

    return pages, processed_files, errors


# ==================================================
# 7. DOCUMENT PROCESSING
# ==================================================

def process_documents(uploaded_files):

    if not uploaded_files:
        st.warning("Please upload at least one PDF.")
        return

    st.session_state["processing_message"] = None

    try:

        with st.status(
            "Preparing your documents...",
            expanded=True
        ) as status:

            st.write("Reading PDF documents...")

            pages, processed_files, errors = (
                extract_uploaded_pdfs(uploaded_files)
            )

            for error in errors:
                st.warning(error)

            if not pages:

                st.session_state["rag_data"] = None

                status.update(
                    label="Document processing failed.",
                    state="error"
                )
                return

            st.write("Creating text chunks...")

            chunks = create_document_chunks(pages)

            if not chunks:

                st.session_state["rag_data"] = None

                status.update(
                    label="No text chunks were created.",
                    state="error"
                )
                return

            st.write("Loading embedding model...")

            model = get_embedding_model()

            st.write("Generating embeddings...")

            texts = [
                chunk["text"]
                for chunk in chunks
            ]

            embeddings = generate_embeddings(
                model,
                chunks,
                show_progress_bar=False,
            )

            sources = [
                chunk["metadata"]["source"]
                for chunk in chunks
            ]

            page_ranges = [
                chunk["metadata"]["page_range"]
                for chunk in chunks
            ]

            chunk_numbers = [
                chunk["metadata"]["chunk_number"]
                for chunk in chunks
            ]

            unique_pages = {
                (
                    page["metadata"]["source"],
                    page["metadata"]["page"]
                )
                for page in pages
            }

            st.session_state["rag_data"] = {
                "embeddings": embeddings,
                "texts": texts,
                "sources": sources,
                "page_ranges": page_ranges,
                "chunk_numbers": chunk_numbers,
                "pages": len(unique_pages),
                "chunks": len(chunks),
                "documents": processed_files,
                "model": model,
            }

            # New documents start a fresh conversation.
            st.session_state["chat_history"] = []

            st.session_state["processing_message"] = (
                f"{len(processed_files)} document(s) "
                "processed successfully."
            )

            status.update(
                label="Documents processed successfully!",
                state="complete",
                expanded=False,
            )

    except Exception as error:

        st.session_state["rag_data"] = None

        st.error(
            f"Document processing failed: {error}"
        )


# ==================================================
# 8. SIDEBAR: DOCUMENT MANAGEMENT + SETTINGS
# ==================================================

with st.sidebar:

    st.markdown(
        """
        <div style="padding: 10px 0 18px 0;">
            <div style="font-size: 31px;">📘</div>
            <div class="sidebar-title">RAG Assistant</div>
            <div class="sidebar-subtitle">
                LOCAL DOCUMENT INTELLIGENCE
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.divider()

    st.markdown(
        '<div class="section-label">01 · YOUR DOCUMENTS</div>',
        unsafe_allow_html=True,
    )

    uploaded_files = st.file_uploader(
        "Upload PDF files",
        type=["pdf"],
        accept_multiple_files=True,
        help="You can upload multiple text-based PDF documents.",
    )

    if uploaded_files:

        st.caption(
            f"{len(uploaded_files)} PDF file(s) selected"
        )

        for file in uploaded_files:

            st.markdown(
                f"📄 **{file.name}**"
            )

            st.caption(
                f"{file.size / 1024:.1f} KB"
            )

    process_clicked = st.button(
        "Process Documents",
        type="primary",
        use_container_width=True,
        disabled=not uploaded_files,
    )

    if process_clicked:
        process_documents(uploaded_files)

    if st.session_state["processing_message"]:

        st.success(
            st.session_state["processing_message"]
        )

    # Display currently processed documents.
    if st.session_state["rag_data"] is not None:

        st.markdown("**Processed documents**")

        for document in (
            st.session_state["rag_data"]["documents"]
        ):

            st.caption(
                f"✓ {document['name']} "
                f"({document['pages']} pages)"
            )

    st.divider()

    # Retrieval settings remain in the sidebar.
    st.markdown(
        '<div class="section-label">02 · RETRIEVAL SETTINGS</div>',
        unsafe_allow_html=True,
    )

    with st.expander("Advanced settings", expanded=False):

        top_k = st.slider(
            "Chunks to retrieve",
            min_value=1,
            max_value=5,
            value=DEFAULT_TOP_K,
            help="Number of document chunks passed to Qwen.",
        )

        similarity_threshold = st.slider(
            "Minimum similarity",
            min_value=0.0,
            max_value=0.8,
            value=DEFAULT_SIMILARITY,
            step=0.05,
            help=(
                "Filters semantic-search candidates before the "
                "Cross-Encoder re-ranks them."
            ),
        )

    st.divider()

    st.markdown("**LOCAL AI MODELS**")
    st.caption("Qwen2.5 3B · Answer generation")
    st.caption("all-MiniLM-L6-v2 · Semantic retrieval")
    st.caption("MS MARCO MiniLM · Cross-Encoder re-ranking")

    st.markdown("**TECHNOLOGY**")

    st.caption(
        "Python · PyTorch · NumPy · "
        "Sentence Transformers · Ollama"
    )

    st.success("Local processing")


# ==================================================
# 9. MAIN HERO
# ==================================================

hero_html = (
    '<div class="hero-card">'
    '<div class="hero-label">RETRIEVAL-AUGMENTED GENERATION</div>'
    '<div class="hero-title">Your documents. Your answers.</div>'
    '<div class="hero-description">'
    'Upload your PDFs and ask questions in natural language. '
    'Find relevant information and generate grounded answers '
    'using your documents.'
    '</div>'
    '</div>'
)

st.markdown(
    hero_html,
    unsafe_allow_html=True
)


# ==================================================
# 10. DOCUMENT OVERVIEW
# ==================================================

rag_data = st.session_state["rag_data"]

if rag_data is None:

    st.info(
        "Get started by uploading one or more PDFs in the sidebar "
        "and selecting Process Documents."
    )

    st.markdown("### What you can ask")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown("📖 **Definitions**")
        st.caption("Ask for concepts and explanations.")

    with col2:
        st.markdown("💡 **Examples**")
        st.caption("Request examples based on your documents.")

    with col3:
        st.markdown("🔎 **Document search**")
        st.caption("Find information across uploaded PDFs.")

else:

    st.markdown("### Document overview")

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "PDF Documents",
        len(rag_data["documents"])
    )

    col2.metric(
        "Text Pages",
        rag_data["pages"]
    )

    col3.metric(
        "Text Chunks",
        rag_data["chunks"]
    )

    col4.metric(
        "Vector Dimensions",
        rag_data["embeddings"].shape[1]
    )

    with st.expander("View document details"):

        for document in rag_data["documents"]:

            st.markdown(
                f"📄 **{document['name']}**"
            )

            st.caption(
                f"{document['pages']} pages · "
                f"{document['size'] / 1024:.1f} KB"
            )


# ==================================================
# 11. CONVERSATION HEADER + MAIN-AREA BUTTONS
# ==================================================

st.divider()

chat_title, new_chat_col, clear_chat_col = st.columns(
    [5, 1.5, 1.5],
    vertical_alignment="center",
)

with chat_title:
    st.markdown("### Document conversation")

with new_chat_col:

    if st.button(
        "＋ New Chat",
        key="main_new_chat",
        use_container_width=True,
        disabled=rag_data is None,
    ):

        st.session_state["chat_history"] = []
        st.rerun()

with clear_chat_col:

    if st.button(
        "Clear History",
        key="main_clear_history",
        use_container_width=True,
        disabled=not st.session_state["chat_history"],
    ):

        st.session_state["chat_history"] = []
        st.rerun()


# ==================================================
# 12. CHAT HISTORY
# ==================================================

if rag_data is not None:

    if not st.session_state["chat_history"]:

        # Build the welcome card as a compact HTML string.
        # This prevents Markdown from rendering HTML as a code block.
        empty_state_html = (
            '<div style="'
            'background:linear-gradient(120deg,#102d4d,#123b60);'
            'border:1px solid #2e6b9e;'
            'border-radius:15px;'
            'padding:22px;'
            'margin:12px 0;'
            '">'
            '<div style="font-size:28px;">💬</div>'
            '<div style="color:white;font-size:19px;'
            'font-weight:700;margin-top:8px;">'
            'Start a conversation'
            '</div>'
            '<div style="color:#c4ddf5;font-size:14px;'
            'margin-top:7px;">'
            'Ask a question about your uploaded documents. '
            'You can also ask follow-up questions.'
            '</div>'
            '</div>'
        )

        st.markdown(
            empty_state_html,
            unsafe_allow_html=True,
        )

    for chat in st.session_state["chat_history"]:

        with st.chat_message("user", avatar="👤"):
            st.markdown(chat["question"])

        with st.chat_message("assistant", avatar="📘"):

            if (
                chat.get("retrieval_query")
                and chat["retrieval_query"] != chat["question"]
            ):

                st.caption(
                    f"Interpreted question: {chat['retrieval_query']}"
                )

            st.markdown(chat["answer"])

            sources = chat.get("sources", [])

            if sources:

                with st.expander(
                    f"View retrieved sources ({len(sources)})"
                ):

                    for index, source in enumerate(
                        sources,
                        start=1
                    ):

                        st.markdown(
                            f"**{index}. {source['source']}**"
                        )

                        st.caption(
                            f"Pages {source['page_range']} · "
                            f"Chunk {source['chunk_number']}"
                        )

                        if "rerank_score" in source:

                            st.caption(
                                f"Cross-Encoder {source['rerank_score']:.4f} | "
                                f"Semantic {source['semantic_score']:.4f}"
                            )

                        else:
                            # Support older chat history entries.
                            st.caption(
                                f"Semantic {source.get('semantic_score', source.get('score', 0.0)):.4f}"
                            )

                        st.write(source["text"])

                        if index != len(sources):
                            st.divider()


# ==================================================
# 13. CHAT INPUT + RAG PROCESSING
# ==================================================

if rag_data is not None:

    question = st.chat_input(
        "Ask a question about your documents..."
    )

    if question:

        history_context = (
            st.session_state["chat_history"][-4:]
        )

        try:

            model = rag_data["model"]

            # Step 1: Resolve follow-up questions.
            with st.spinner("Understanding your question..."):

                retrieval_query = resolve_follow_up_question(
                    question,
                    history_context,
                )

            # Step 2: Retrieve and re-rank relevant chunks.
            # The outer spinner provides the visible progress message.
            # The model's own black cache spinner is disabled.

            with st.spinner(
                "Retrieving and re-ranking relevant passages..."
            ):

                reranker_model = get_reranker_model()

                retrieved_chunks = search_documents(
                    query=retrieval_query,
                    model=model,
                    embeddings=rag_data["embeddings"],
                    texts=rag_data["texts"],
                    sources=rag_data["sources"],
                    pages=rag_data["page_ranges"],
                    chunk_numbers=rag_data["chunk_numbers"],
                    top_k=top_k,
                    min_similarity=similarity_threshold,
                    candidate_k=max(10, top_k * 4),
                    reranker_model=reranker_model,
                )

            answer = ""
            relevant_sources = []

            if not retrieved_chunks:

                answer = (
                    "I could not find relevant information "
                    "in the uploaded documents."
                )

            else:

                relevant_sources = retrieved_chunks

                # Step 3: Generate answer using Qwen.
                with st.spinner(
                    "Preparing your answer using local Qwen..."
                ):

                    answer = generate_answer(
                        question,
                        relevant_sources,
                        chat_history=history_context,
                    )

            # Step 4: Save the conversation.
            st.session_state["chat_history"].append({
                "question": question,
                "answer": answer,
                "sources": relevant_sources,
                "retrieval_query": retrieval_query,
            })

            st.rerun()

        except Exception as error:

            st.error(
                f"Unable to process your question: {error}"
            )


# ==================================================
# 14. FOOTER
# ==================================================

st.markdown("---")

footer_html = (
    '<div style="text-align:center;color:#9bb8d5;'
    'font-size:12px;padding:10px;">'
    'RAG Document Assistant · Built with Python, PyTorch, '
    'Sentence Transformers, Ollama and Streamlit'
    '<br>Local document retrieval and generation'
    '</div>'
)

st.markdown(
    footer_html,
    unsafe_allow_html=True
)