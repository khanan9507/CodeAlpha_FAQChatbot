# AskBot — Chatbot for FAQs
🔗 **Live Demo:** [Try AskBot here](https://codealpha-faqchatbot-l2mi.onrender.com/)

> ⚠️ Hosted on Render's free tier — first load may take 10-20 seconds if the app was idle.
> 
**CodeAlpha AI Internship — Task 2**

A simple chatbot I built that answers frequently asked questions using
classic NLP techniques: text preprocessing + TF-IDF vectorization +
cosine similarity matching.

## How it works
1. `faqs.json` stores a list of question-answer pairs (currently filled
   with CodeAlpha internship FAQs as an example).
2. On startup, all FAQ questions are preprocessed (lowercased, punctuation
   stripped) and converted into TF-IDF vectors.
3. When a user asks something, their message is preprocessed and vectorized
   the same way, then compared to every FAQ using cosine similarity.
4. The best-matching FAQ's answer is returned. If nothing matches well
   enough, the bot lets the user know it doesn't have an answer for that.

## Setup & Run

```bash
python -m venv venv
source venv/bin/activate      # on Windows: venv\Scripts\activate
pip install -r requirements.txt
python app.py
```

Open **http://127.0.0.1:5001** in your browser.

## Project structure
faq-chatbot/
├── app.py
├── faqs.json
├── templates/
│   └── index.html
├── requirements.txt
└── README.md

## Features
- Matches user questions to the closest FAQ using cosine similarity
- Shows a match confidence score with each answer
- Clean chat-style interface with suggested question chips
- Easy to customize — just edit `faqs.json` with your own questions

## Tech stack
Python, Flask, scikit-learn (TF-IDF + cosine similarity), HTML/CSS/JavaScript

## About this project
This project was built as part of my **CodeAlpha AI Internship**, under
**Task 2: Chatbot for FAQs**.
---

**Author:** Chaudhari Khanan Amit
