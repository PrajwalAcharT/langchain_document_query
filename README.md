# Part 2 — Document Querying

Load text and PDF files, split them into chunks, and ask questions about the content.

---

## What You Learn

- Load `.txt` files with `TextLoader`
- Load `.pdf` files with `PyPDFLoader`
- Understand the `Document` object (`page_content` + `metadata`)
- Split large documents with `RecursiveCharacterTextSplitter`
- Build a two-variable prompt: `{context}` + `{question}`
- See why sending ALL chunks (stuffing) hits token limits

---

## Setup

```bash
cd langchain_learn_document_quier
langchain_demo\Scripts\activate
pip install -r requirements.txt
```

Create a `.env` file:
```
GROQ_API_KEY=your_key_here
```

---

## Files

| File | What it does |
|---|---|
| `langchain_rag.ipynb` | Step-by-step notebook — start here |
| `rag_core.py` | Core logic: load, split, ask |
| `flask_app.py` | Web app: upload file → ask question |
| `flask_app.html` | HTML template (no CSS) |
| `streamlit_app.py` | Streamlit version |
| `sample.txt` | Sample document for demos |
| `GUIDE.md` | Deep explanation with real-life analogies |

---

## Run

```bash
# Notebook
jupyter notebook langchain_rag.ipynb

# Flask
python flask_app.py
# Open: http://localhost:5000

# Streamlit
streamlit run streamlit_app.py
```

---

## Next

Move to **Part 3** → `Langchain_lear_RAG`
Learn embeddings, vector stores, and true RAG — so documents of any size work.
