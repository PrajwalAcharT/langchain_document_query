
# Flask app — Python only, no HTML here.
# The HTML lives in flask_app.html (same folder).

import os
import tempfile
from flask import Flask, request, render_template_string
from rag_core import load_txt, load_pdf, split, ask

app = Flask(__name__)

# Store chunks between requests (simple in-memory state)
chunks = []
loaded_filename = ""


def render(question="", answer=""):
    html = open("flask_app.html").read()
    return render_template_string(html,
                                  filename=loaded_filename,
                                  chunk_count=len(chunks),
                                  question=question,
                                  answer=answer)


@app.route("/")
def index():
    return render()


@app.route("/upload", methods=["POST"])
def upload():
    global chunks, loaded_filename

    f = request.files.get("file")
    if not f or f.filename == "":
        return render(answer="No file selected. Please choose a .txt or .pdf file.")

    if f.filename.endswith(".pdf"):
        docs = load_pdf(f.read())
    else:
        # TextLoader needs a file path — save to a temp file first
        with tempfile.NamedTemporaryFile(suffix=".txt", delete=False, mode="wb") as tmp:
            tmp.write(f.read())
            tmp_path = tmp.name
        docs = load_txt(tmp_path)
        os.unlink(tmp_path)

    chunks = split(docs)
    loaded_filename = f.filename
    return render()


@app.route("/ask", methods=["POST"])
def ask_question():
    question = request.form.get("question", "").strip()

    if not chunks:
        return render(answer="Please upload a document first.")
    if not question:
        return render(answer="Please type a question.")

    return render(question=question, answer=ask(question, chunks))


if __name__ == "__main__":
    app.run(debug=True, port=5000)
