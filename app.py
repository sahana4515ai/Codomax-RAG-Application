import streamlit as st
import os
import time
import hashlib
import chromadb

from google import genai
from pypdf import PdfReader

# ---------------- PAGE CONFIG ----------------

st.set_page_config(
    page_title="Chat With Your Documents",
    page_icon="📚",
    layout="wide"
)

st.title("📚 Chat With Your Documents")
st.caption("An AI-powered RAG application using Gemini and ChromaDB")

# ---------------- API CONNECTION ----------------

api_key = os.getenv("GEMINI_API_KEY")

if not api_key:
    try:
        api_key = st.secrets["GEMINI_API_KEY"]
    except Exception:
        api_key = None

if not api_key:
    st.error("Gemini API key not found. Configure GEMINI_API_KEY.")
    st.stop()

client = genai.Client(api_key=api_key)

# ---------------- VECTOR DATABASE ----------------

chroma_client = chromadb.PersistentClient(
    path="chroma_db"
)

collection = chroma_client.get_or_create_collection(
    name="documents"
)

# ---------------- SESSION STATE ----------------

if "active_document" not in st.session_state:
    st.session_state.active_document = None

# ---------------- PDF UPLOAD ----------------

uploaded_file = st.file_uploader(
    "Upload your PDF document",
    type=["pdf"]
)

if uploaded_file:

    file_hash = hashlib.sha256(
        uploaded_file.getvalue()
    ).hexdigest()[:16]

    try:
        reader = PdfReader(uploaded_file)

        document_text = ""

        for page in reader.pages:
            document_text += (page.extract_text() or "") + "\n"

        if not document_text.strip():
            st.error("No readable text found in this PDF.")
            st.stop()

        st.success("Document text extracted successfully!")

        # ---------------- CHUNKING ----------------

        chunk_size = 1000
        overlap = 150

        chunks = []

        for i in range(
            0,
            len(document_text),
            chunk_size - overlap
        ):
            chunk = document_text[i:i + chunk_size]

            if chunk.strip():
                chunks.append(chunk)

        st.subheader("Document Processing")

        col1, col2 = st.columns(2)

        col1.metric("Total Characters", len(document_text))
        col2.metric("Total Chunks", len(chunks))

        # ---------------- EMBEDDINGS ----------------

        existing = collection.get(
            where={"file_hash": file_hash},
            limit=1
        )

        if existing["ids"]:
            st.success("This document is already stored in ChromaDB.")

        else:
            if st.button("Generate Embeddings and Store"):

                progress = st.progress(0)
                status = st.empty()

                all_embeddings = []

                try:
                    batch_size = 50

                    total_batches = (
                        len(chunks) + batch_size - 1
                    ) // batch_size

                    for batch_number, start in enumerate(
                        range(0, len(chunks), batch_size)
                    ):

                        batch = chunks[
                            start:start + batch_size
                        ]

                        status.write(
                            f"Generating embeddings: "
                            f"Batch {batch_number + 1}/{total_batches}"
                        )

                        # Retry if temporary quota limit occurs
                        for attempt in range(3):

                            try:
                                result = client.models.embed_content(
                                    model="gemini-embedding-001",
                                    contents=batch
                                )

                                break

                            except Exception as error:

                                if "429" in str(error) and attempt < 2:
                                    wait_time = 60 * (attempt + 1)

                                    status.warning(
                                        f"API quota reached. "
                                        f"Retrying in {wait_time} seconds..."
                                    )

                                    time.sleep(wait_time)

                                else:
                                    raise error

                        batch_embeddings = [
                            item.values
                            for item in result.embeddings
                        ]

                        all_embeddings.extend(batch_embeddings)

                        progress.progress(
                            (batch_number + 1) / total_batches
                        )

                        # Space out requests
                        if batch_number < total_batches - 1:
                            time.sleep(10)

                    # ---------------- STORE IN CHROMADB ----------------

                    ids = [
                        f"{file_hash}_{i}"
                        for i in range(len(chunks))
                    ]

                    metadatas = [
                        {
                            "source": uploaded_file.name,
                            "file_hash": file_hash
                        }
                        for _ in chunks
                    ]

                    collection.upsert(
                        ids=ids,
                        documents=chunks,
                        embeddings=all_embeddings,
                        metadatas=metadatas
                    )

                    st.session_state.active_document = file_hash

                    st.success("Embeddings generated successfully!")
                    st.success("Document stored in ChromaDB!")

                    st.metric(
                        "Stored Embeddings",
                        len(all_embeddings)
                    )

                except Exception as error:
                    st.error(f"Processing failed: {error}")

        # ---------------- DOCUMENT Q&A ----------------

        st.divider()
        st.subheader("💬 Ask Questions About Your Document")

        if existing["ids"] or (
            st.session_state.active_document == file_hash
        ):

            question = st.text_input(
                "Enter your question"
            )

            if st.button("Get Answer"):

                if not question.strip():
                    st.warning("Please enter a question.")

                else:

                    try:
                        # Embed the question
                        query_result = client.models.embed_content(
                            model="gemini-embedding-001",
                            contents=[question]
                        )

                        query_vector = (
                            query_result.embeddings[0].values
                        )

                        # Retrieve relevant chunks
                        results = collection.query(
                            query_embeddings=[query_vector],
                            n_results=3,
                            where={"file_hash": file_hash}
                        )

                        retrieved_chunks = results["documents"][0]

                        context = "\n\n".join(retrieved_chunks)

                        # Generate answer using retrieved context
                        prompt = f"""
                        You are a helpful document question-answering assistant.

                        Answer the question using ONLY the context below.

                        If the answer is not available in the context,
                        clearly say that the document does not contain
                        enough information.

                        Context:
                        {context}

                        Question:
                        {question}

                        Answer:
                        """

                        response = client.models.generate_content(
                            model="gemini-3.5-flash-lite",
                            contents=prompt
                        )

                        st.subheader("AI Answer")
                        st.write(response.text)

                        with st.expander("View Retrieved Context"):
                            for index, chunk in enumerate(
                                retrieved_chunks
                            ):
                                st.write(f"Chunk {index + 1}")
                                st.write(chunk)

                    except Exception as error:
                        st.error(f"Question answering failed: {error}")

    except Exception as error:
        st.error(f"PDF processing failed: {error}")