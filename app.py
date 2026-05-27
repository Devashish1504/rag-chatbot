import os

from flask import Flask, render_template, request

from utils.pdf_loader import load_and_split_pdf

from utils.pinecone_store import store_chunks

from utils.chatbot import ask_question

app = Flask(__name__)

UPLOAD_FOLDER = "uploads"

os.makedirs(UPLOAD_FOLDER, exist_ok=True)

@app.route("/")
def home():

    return render_template("index.html")

# Upload PDF
@app.route("/upload", methods=["POST"])
def upload_pdf():

    pdf_file = request.files["pdf_file"]

    if pdf_file:

        pdf_path = os.path.join(
            UPLOAD_FOLDER,
            pdf_file.filename
        )

        pdf_file.save(pdf_path)

        chunks = load_and_split_pdf(pdf_path)

        store_chunks(chunks)

        return render_template(
            "index.html",
            answer="PDF uploaded and processed successfully!"
        )

# Ask Question
@app.route("/ask", methods=["POST"])
def ask():

    query = request.form["query"]

    answer = ask_question(query)

    return render_template(
        "index.html",
        answer=answer
    )

if __name__ == "__main__":

    app.run(debug=True)