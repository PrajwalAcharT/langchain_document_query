# Document Querying with LangChain — Complete Guide

This is **Part 2** of the LangChain teaching series.

Part 1 (`langchain_learn`) covered: connecting to an AI, prompt templates, LCEL chains, streaming, and conversation memory.

This project introduces a new layer: **working with files**. You will learn to load text and PDF files, split them into manageable pieces, and build a chain that answers questions about the document — not from the AI's general knowledge, but specifically from the content you provide.

---

## The Big Picture

Imagine you are a corporate librarian. A new employee asks you: *"What does our company's safety policy say about working at heights?"*

You have two options:
- **Option A** — Answer from memory. Fast, but you might misremember or mix it up with a different company's policy.
- **Option B** — Fetch the actual safety document, find the relevant section, and read it out loud to the employee.

Option B is what this project teaches. The AI is the employee asking questions. You are the code — you fetch the document, find the relevant text, and hand it to the AI.

This pattern — **"here is the document, now answer the question"** — is the foundation of RAG (Retrieval-Augmented Generation), which you will learn in the next project.

---

## How to Use This Guide

The guide follows the same step numbering as `langchain_rag.ipynb`. Run the notebook first, then return here when you want deeper explanations or real-life analogies.

---

## Step 1 — Setup

**What it does:**
Loads the Groq API key from your `.env` file and initialises the AI model.

**You already know this from Part 1.** The only new detail is that you now need `langchain-community` installed (for the document loaders). It is included in `requirements.txt`.

```
Load .env → GROQ_API_KEY is in memory → init_chat_model creates the AI connection
```

**If this cell fails:**
- Check that `.env` exists in this folder with `GROQ_API_KEY=...`
- Run `pip install -r requirements.txt`

---

## Step 2 — What is a Document Object?

**What it does:**
Introduces the `Document` class — LangChain's standard way to carry text around the system.

**Why not just use a string?**
If you store text as a plain string, you lose track of where it came from. Once you have loaded 50 chunks from a 300-page PDF, you cannot tell which chunk came from which page. The `Document` object solves this.

**The library book analogy:**

```
Plain string:
  "LangChain is a framework for building LLM applications..."
  (no idea which file, which page, which chapter)

Document object:
  page_content: "LangChain is a framework for building LLM applications..."
  metadata:     {"source": "langchain_docs.pdf", "page": 4}
```

A `Document` is like a **library book**:
- `page_content` = everything printed inside the book (the actual text)
- `metadata` = the label on the spine — title, author, page number, source URL

In simple scripts you mainly use `page_content`. In production systems, `metadata` becomes essential for showing users *which page* the answer came from.

**The two fields:**

- **`page_content`** — the raw text string. This is what gets sent to the AI.
- **`metadata`** — a Python dictionary. Common keys: `"source"` (filename), `"page"` (page number in a PDF).

---

## Step 3 — Load a Text File with TextLoader

**What it does:**
Reads a `.txt` file from disk and wraps its content in a `Document` object.

**The librarian analogy:**
`TextLoader` is the **librarian** who fetches a single specific book for you. You hand them the title (file path). They hand back the book (a list of `Document` objects).

**Why does it return a list when there is only one file?**
Because the interface is designed to be consistent. Whether you load one `.txt` file (1 Document) or a 100-page PDF (100 Documents, one per page), the code that uses the result is identical:

```python
# Works for both TextLoader and PyPDFLoader
for doc in docs:
    print(doc.page_content[:200])
```

If TextLoader returned a single Document instead of a list, you would need to write different handling code for each loader type. The list makes them interchangeable.

**What you see in the output:**

```
Documents loaded: 1

page_content (first 300 chars):
LangChain is a Python framework that makes it easier to build applications
powered by large language models (LLMs). Instead of writing raw API calls,
LangChain gives you structured building blocks...

metadata:
{'source': 'sample.txt'}
```

The `metadata` here is minimal — just the filename. When you load a PDF, `metadata` becomes richer.

---

## Step 4 — Load a PDF with PyPDFLoader

**What it does:**
Reads a PDF file and returns one `Document` per page, with page number in `metadata`.

**The binder analogy:**
If `TextLoader` is the librarian fetching a paperback novel (one piece), `PyPDFLoader` is the librarian fetching a **three-ring binder** and handing you each page separately with a sticky note showing the page number.

```
TextLoader result:
  [Document(page_content="all the text...", metadata={"source": "file.txt"})]
                         ^one document, whole file

PyPDFLoader result:
  [Document(page_content="page 1 text...", metadata={"source": "file.pdf", "page": 0}),
   Document(page_content="page 2 text...", metadata={"source": "file.pdf", "page": 1}),
   Document(page_content="page 3 text...", metadata={"source": "file.pdf", "page": 2}),
   ...]
                         ^one document per page, with page number
```

**Why is `"page": 0` and not `"page": 1`?**
Python lists and PDF page numbers are both zero-indexed internally. Page 0 in metadata = page 1 of the PDF in real life.

**Why not use raw PyPDF2 directly?**
You could. But using `PyPDFLoader` means:
- You get `Document` objects, not strings — everything downstream (splitter, chain) expects `Document` objects
- You get `metadata` automatically — no need to track page numbers yourself
- Your code works the same way as the rest of LangChain — consistent interface

---

## Step 5 — Why Split? The Token Limit Problem

**What it does:**
Explains why you cannot just send an entire document to the AI at once.

**The context window:**
Every AI model can only read a limited amount of text at one time. This limit is called the **context window**, measured in **tokens** (roughly: words, punctuation marks, and parts of words).

```
Model             Context window
──────────────────────────────────────────
Groq qwen3-32b    ~32,768 tokens
GPT-4o            ~128,000 tokens
Claude 3.5        ~200,000 tokens
```

**Real document sizes:**
```
Document                    Approx. tokens
──────────────────────────────────────────
1-page email                ~300
10-page report              ~5,000
100-page book               ~50,000
300-page PhD thesis         ~150,000
Company wiki (10,000 pages) ~5,000,000
```

A 300-page thesis exceeds qwen3-32b's limit. A company wiki exceeds every model's limit.

**The photocopier analogy:**

Imagine a professor assigning a 500-page textbook. Instead of handing students the entire book, they photocopy it into **20-page sections** — small enough for one person to read in one sitting.

That is exactly what `RecursiveCharacterTextSplitter` does:
- **`chunk_size`** = how many characters (roughly: letters) per section
- **`chunk_overlap`** = how many characters are repeated at the start of the next section

**Why overlap?**

Without overlap, a sentence that straddles two chunks gets split in the middle:

```
Chunk 1: "...the results showed a significant correlation between temperature and"
Chunk 2: "yield, which surprised the research team..."
```

The AI reading chunk 1 alone does not know about "yield". The AI reading chunk 2 alone does not know the correlation is about "temperature". The answer might be wrong for both.

With overlap, chunk 2 starts a little before the boundary:

```
Chunk 1: "...the results showed a significant correlation between temperature and"
Chunk 2: "correlation between temperature and yield, which surprised the research team..."
```

Now both chunks have enough context to make sense on their own.

---

## Step 6 — Inspect the Chunks

**What it does:**
Prints the first two chunks and proves the overlap is working.

**What to look for:**
Run the "Overlap proof" print line. The last 50 characters of chunk 1 should match the first 50 characters of chunk 2 — exactly.

**What you see:**

```
Total chunks: 8

--- Chunk 1 ---
LangChain is a Python framework that makes it easier to build applications
powered by large language models (LLMs). Instead of writing raw API calls,
LangChain gives you structured building blocks...

--- Chunk 2 ---
LangChain gives you structured building blocks for prompts, models, chains...

--- Overlap proof ---
Last 50 chars of chunk 1:  '...LangChain gives you structured building blocks'
First 50 chars of chunk 2: 'LangChain gives you structured building blocks...'
```

If the overlap proof lines match, the splitter is working correctly.

**Chunk metadata:**

```python
print(chunks[0].metadata)
# {'source': 'sample.txt', 'start_index': 0}
```

The splitter preserves the original `metadata` from the Document it came from, and adds `start_index` (character position in the original file where this chunk began).

---

## Step 7 — Build the Document Q&A Prompt

**What it does:**
Creates a prompt with two placeholders: `{context}` (the document text) and `{question}` (the user's question).

**Why two placeholders instead of one?**

In Part 1, you only needed `{question}`:

```python
# Part 1 — one placeholder
prompt = ChatPromptTemplate.from_messages([
    ("system", "You are a helpful assistant."),
    ("human", "{question}"),
])
```

That works when the AI can use its general knowledge to answer. But in document Q&A, you want the AI to answer **only from the document**. So you pass the document text as context inside the system message:

```python
# Part 2 — two placeholders
prompt = ChatPromptTemplate.from_messages([
    ("system", "Answer ONLY using the document below. If the answer is not in the document, say so. Document: {context}"),
    ("human", "{question}"),
])
```

**The exam analogy:**

```
{context}  = the study material you hand the student before the exam
{question} = the exam question
```

The instruction "Answer ONLY using the document below" is the rule: *"Write answers based only on what you studied — do not guess or bring in outside knowledge."*

**What `prompt.input_variables` shows:**

```python
print(prompt.input_variables)
# ['context', 'question']
```

LangChain automatically detects the placeholders. When you call `chain.invoke()`, you must provide both.

---

## Step 8 — Format Documents and Ask a Question

**What it does:**
Joins all chunk texts into one context string, then calls `chain.invoke()` with both `context` and `question`.

**The research assistant analogy:**

You are a research assistant preparing a briefing pack for an expert:

```
Step 1: Collect relevant pages from the library (the chunks)
Step 2: Staple them into one packet                 ← format_docs() / "\n\n".join(...)
Step 3: Hand the packet + the question to the expert ← chain.invoke({context, question})
Step 4: Receive the expert's answer                  ← the returned string
```

**The format step:**

```python
context = "\n\n".join(chunk.page_content for chunk in chunks)
```

This joins every chunk's text with two blank lines between them. The double newline is a conventional separator — it tells the AI "this is the boundary between two separate passages".

**What the AI sees:**

```
System: Answer ONLY using the document below. If the answer is not in the document,
        say so. Document: LangChain is a Python framework...

        [chunk 2 text]

        [chunk 3 text]

        [chunk 4 text]
```

**Calling chain.invoke() with two variables:**

```python
answer = chain.invoke({
    "context": context,
    "question": "What is LangChain?"
})
```

In Part 1 you only passed `{"question": ...}`. Now you pass a dictionary with both keys. If you forget either one, LangChain raises a `KeyError` — a good reminder that both inputs are required.

---

## Step 9 — Stream the Answer

**What it does:**
Streams the answer token-by-token using `.stream()`.

**You already know streaming from Part 1.** The only change here is the input dictionary — you now pass both `context` and `question`:

```python
# Part 1 streaming
for chunk in chain.stream({"question": "..."}):
    print(chunk, end="", flush=True)

# Part 2 streaming — same, just add context
for chunk in chain.stream({"context": context, "question": "..."}):
    print(chunk, end="", flush=True)
```

Everything else — how tokens appear one at a time, `end=""` to stay on the same line, `flush=True` to force immediate output — is identical to Part 1.

---

## Step 10 — The Limitation: Context Size

**What it does:**
Measures the size of the context string and compares it to real-world document sizes — demonstrating why the "stuffing" approach hits limits.

**What is stuffing?**
Sending ALL document text as context is called **context stuffing** (or just "stuffing"). It is the simplest approach:

```
Stuffing:
  [all of chunk 1] + [all of chunk 2] + ... + [all of chunk N]  →  AI
```

**When stuffing works:** Small documents (a few pages, a short report). The entire text fits in the context window.

**When stuffing breaks:** Large documents (a textbook, a legal archive, a knowledge base). The text exceeds the model's token limit.

**The exam notes analogy:**

```
Stuffing = carrying all your notes into an exam room

The exam room has a maximum:  "No more than 30 pages of notes."

Short summary sheet (3 pages)  → fine
Full textbook (800 pages)      → security guard turns you away at the door
```

Token limits are the security guard. `context window exceeded` is the error you get.

**Why not just use a model with a bigger context window?**

Bigger context windows cost more (more tokens = higher API cost) and are slower. More importantly, research shows that AI models perform *worse* on long contexts — the answer tends to get "lost in the middle" of a very long document.

The smarter solution is to only send the *most relevant* chunks to the AI — not everything. That is what RAG does.

---

## What's Next — RAG

You now know how to:

- **Load documents** with `TextLoader` (`.txt`) and `PyPDFLoader` (`.pdf`)
- **Inspect** the `Document` object — `page_content` and `metadata`
- **Split** large documents with `RecursiveCharacterTextSplitter`
- **Understand** chunk size and overlap — why overlap prevents lost context
- **Build a Document Q&A chain** with a `{context}` + `{question}` prompt
- **See the limitation** — stuffing all chunks fails for large documents

---

**RAG — Retrieval-Augmented Generation** solves the limitation.

Instead of sending ALL chunks to the AI, RAG:

```
Your question: "What is the refund policy?"
                      ↓
Step 1: EMBED — convert every chunk into a vector of numbers (its "meaning fingerprint")
Step 2: STORE  — save all vectors in a vector database
Step 3: SEARCH — find the 3-5 chunks most similar to the question (by math, not keywords)
Step 4: SEND   — send only those relevant chunks to the AI, not everything
Step 5: ANSWER — AI answers based on the small relevant selection
```

The key insight: instead of "give the AI everything", RAG says "give the AI only what is relevant."

---

## Running the Real Apps

**Flask App** — upload a file, ask questions in a browser:
```bash
python flask_app.py
# Open: http://localhost:5000
```

Flow:
1. Upload a `.txt` or `.pdf` file using the form
2. The page shows the filename and how many chunks the file was split into
3. Type a question and click Ask
4. The answer appears below — from the document content only

**Streamlit App** — same flow, different interface:
```bash
streamlit run streamlit_app.py
```

The Streamlit app shows `Split into N chunks` after upload so students can see that the splitting step actually ran.

---

## Concepts Summary

```
Step 1  →  Setup              →  Turn the key — start the engine
Step 2  →  Document object    →  The library book: content + label on the spine
Step 3  →  TextLoader         →  Librarian fetches one book by name
Step 4  →  PyPDFLoader        →  Librarian fetches a binder, one page per document
Step 5  →  Why split?         →  The exam room limit — 30 pages of notes max
Step 6  →  Inspect chunks     →  Read the photocopied sections, check the overlap
Step 7  →  Two-variable prompt →  The exam pack: study material + the question
Step 8  →  Format + invoke    →  Staple the pages, hand to the expert, get the answer
Step 9  →  Streaming          →  Expert thinks aloud — you hear each word as it comes
Step 10 →  Token limits       →  The moment you realise the exam room won't fit the textbook
```

---

## Common Errors and Fixes

**`ModuleNotFoundError: langchain_community`**
```bash
pip install langchain-community
```

**`FileNotFoundError: sample.txt`**
Make sure you are running the notebook from the project folder, not a different directory.

**`KeyError: context` when calling chain.invoke()**
You passed `{"question": ...}` but forgot `{"context": ...}`. The two-variable prompt requires both.

**`<think>...</think>` tags appearing in output**
The Qwen model shows its internal reasoning inside `<think>` tags. `rag_core.py` strips them automatically. If you see them in the notebook, it is because the notebook calls the chain directly — use `rag_core.ask()` instead, which includes stripping.

**`ValueError: Invalid file type` in Flask/Streamlit**
The upload form accepts only `.txt` and `.pdf`. Other formats are not supported in this project.
