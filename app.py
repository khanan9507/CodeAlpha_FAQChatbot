"""
CodeAlpha AI Internship — Task 2: Chatbot for FAQs
-------------------------------------------------------------
A simple chatbot that matches a user's question against a stored set
of FAQs using text preprocessing + TF-IDF vectorization + cosine
similarity (no deep learning needed — this is the classic, lightweight
approach the task description asks for).
"""

import json
import re
import string

from flask import Flask, render_template, request, jsonify
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

app = Flask(__name__)

# ---------------------------------------------------------------------
# 1. Load FAQ data
# ---------------------------------------------------------------------
with open("faqs.json", "r", encoding="utf-8") as f:
    FAQS = json.load(f)

FAQ_QUESTIONS = [item["question"] for item in FAQS]
FAQ_ANSWERS = [item["answer"] for item in FAQS]


# ---------------------------------------------------------------------
# 2. Preprocessing helper
# ---------------------------------------------------------------------
def preprocess(text: str) -> str:
    """Lowercase, strip punctuation, collapse whitespace."""
    text = text.lower()
    text = text.translate(str.maketrans("", "", string.punctuation))
    text = re.sub(r"\s+", " ", text).strip()
    return text


PREPROCESSED_QUESTIONS = [preprocess(q) for q in FAQ_QUESTIONS]

# ---------------------------------------------------------------------
# 3. Build the TF-IDF vectorizer once, on startup, over all FAQ questions
# ---------------------------------------------------------------------
vectorizer = TfidfVectorizer(stop_words="english")
faq_vectors = vectorizer.fit_transform(PREPROCESSED_QUESTIONS)

SIMILARITY_THRESHOLD = 0.30  # below this, we admit we don't know the answer


def find_best_answer(user_question: str):
    """
    Preprocess the user's question, vectorize it using the SAME fitted
    vectorizer, and compare against every FAQ question with cosine
    similarity. Return the best-matching answer (or a fallback).
    """
    cleaned = preprocess(user_question)
    if not cleaned:
        return "Could you please type an actual question?", 0.0

    user_vector = vectorizer.transform([cleaned])
    similarities = cosine_similarity(user_vector, faq_vectors)[0]

    best_index = similarities.argmax()
    best_score = similarities[best_index]

    if best_score < SIMILARITY_THRESHOLD:
        return (
            "I'm not sure about that one. Try asking about the internship, "
            "tasks, submission process, or certificate.",
            float(best_score),
        )

    return FAQ_ANSWERS[best_index], float(best_score)


# ---------------------------------------------------------------------
# 4. Routes
# ---------------------------------------------------------------------
@app.route("/")
def index():
    return render_template("index.html", sample_questions=FAQ_QUESTIONS[:4])


@app.route("/ask", methods=["POST"])
def ask():
    data = request.get_json(force=True)
    user_message = (data.get("message") or "").strip()

    if not user_message:
        return jsonify({"error": "Please type a question."}), 400

    answer, score = find_best_answer(user_message)
    return jsonify({"answer": answer, "confidence": round(score, 2)})


if __name__ == "__main__":
    app.run(debug=True, port=5001)
