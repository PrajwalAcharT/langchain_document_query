
#   streamlit run streamlit_app.py

import os
import tempfile
import streamlit as st
from rag_core import load_txt, load_pdf, split, ask

st.title("Document Question Answering")
st.write("Upload a `.txt` or `.pdf` file, then ask questions about it.")

uploaded = st.file_uploader("Upload a document", type=["txt", "pdf"])

if uploaded:

    # Load the file using the right loader
    if uploaded.name.endswith(".pdf"):
        docs = load_pdf(uploaded.read())
    else:
        with tempfile.NamedTemporaryFile(suffix=".txt", delete=False, mode="wb") as tmp:
            tmp.write(uploaded.read())
            tmp_path = tmp.name
        docs = load_txt(tmp_path)
        os.unlink(tmp_path)

    # Split into chunks
    chunks = split(docs)

    st.success(f"Loaded: {uploaded.name}")
    st.info(f"Split into {len(chunks)} chunks")   # students can see splitting happened

    question = st.text_area("Your question", height=100,
                            placeholder="e.g. What is LangChain?")

    if st.button("Ask"):
        if not question.strip():
            st.warning("Please type a question.")
        else:
            with st.spinner("Thinking..."):
                answer = ask(question, chunks)
            st.markdown("### Answer")
            st.write(answer)
