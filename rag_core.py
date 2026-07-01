
import re
import os
import tempfile
from dotenv import load_dotenv
from langchain.chat_models import init_chat_model
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_community.document_loaders import TextLoader, PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

load_dotenv()

# Build the model once — reused for every question
llm = init_chat_model("groq:qwen/qwen3-32b")

# {context} = the document text    {question} = the user's question
prompt = ChatPromptTemplate.from_messages([
    ("system", "Answer ONLY using the document below. If the answer is not in the document, say so. Document: {context}"),
    ("human", "{question}"),
])

# Build the chain once — reused for every question
chain = prompt | llm | StrOutputParser()

# Splitter: 1000 chars per chunk, 100 chars of overlap between chunks
splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=100)


def load_txt(path):
    """Load a .txt file. Returns a list of Document objects."""
    return TextLoader(path, encoding="utf-8").load()


def load_pdf(file_bytes):
    """Load a PDF from raw bytes. Returns a list of Document objects (one per page)."""
    # PyPDFLoader requires a file path, so we write bytes to a temp file first
    with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as tmp:
        tmp.write(file_bytes)
        tmp_path = tmp.name
    docs = PyPDFLoader(tmp_path).load()
    os.unlink(tmp_path)   # delete the temp file after loading
    return docs


def split(docs):
    """Split Document objects into smaller chunks."""
    return splitter.split_documents(docs)


def format_docs(chunks):
    """Join all chunk texts into one single context string."""
    return "\n\n".join(chunk.page_content for chunk in chunks)


def ask(question, chunks):
    """Ask a question about the document. Returns a clean answer string."""
    context = format_docs(chunks)
    raw = chain.invoke({"context": context, "question": question})
    # Strip Qwen's internal <think>...</think> reasoning block
    return re.sub(r'<think>.*?</think>', '', raw, flags=re.DOTALL).strip()
