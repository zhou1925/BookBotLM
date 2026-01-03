# 📘 Personal MiniNoteBookLM

**Personal MiniNoteBookLM** is a personal **Retrieval-Augmented Generation (RAG)** system inspired by **NotebookLM**, built around a **Telegram bot** that allows users to query private books or documents using natural language.

The project is composed of two clearly separated execution flows: an **offline embedding pipeline** and a **real-time inference service**.

---

## 🚀 Features

* Offline document ingestion and embedding
* Semantic search using a vector database
* Context-aware Q&A via Telegram
* FastAPI backend for real-time inference
* Clean, minimal project setup

---

## 🧠 Architecture

### 🔹 Embedding Pipeline (`embedding_pipeline.py`)

This script is responsible for **document ingestion**:

* Extracts text from documents (e.g. PDFs)
* Splits text into chunks
* Generates embeddings using **Gemini**
* Stores vectors and metadata in **Qdrant**

This step is executed **only when new documents are added**.

---

### 🔹 Runtime API & Telegram Bot (`main.py`)

This service handles **real-time user interaction**:

* Receives queries via Telegram or HTTP
* Embeds user queries
* Retrieves relevant context from Qdrant
* Builds grounded prompts
* Generates responses using **Gemini**
* Sends answers back to Telegram users

---

## 🗂️ Repository Structure

```bash
.
├── Dockerfile
├── embedding_pipeline.py   # Offline ingestion & embeddings
├── main.py                 # FastAPI + Telegram bot
├── README.md
└── requirements.txt
```

---

## 🛠️ Tech Stack

* **Backend:** Python, FastAPI
* **Vector Database:** Qdrant
* **LLM & Embeddings:** Gemini
* **Messaging Platform:** Telegram Bot API

---

## ⚙️ Environment Variables

Create a `.env` file based on the example below:

```env
GEMINI_API_KEY=your_api_key_here
QDRANT_DB_URL=https://your-qdrant-url
QDRANT_API_KEY=your_qdrant_api_key
TELEGRAM_TOKEN=your_telegram_bot_token
```

---

## ▶️ How to Run

### 1️⃣ Ingest Documents

Run the embedding pipeline to index your documents:

```bash
python embedding_pipeline.py
```

### 2️⃣ Start the API & Telegram Bot

Run the FastAPI server:

```bash
uvicorn main:app --reload
```

---

## 🎯 Purpose

This project demonstrates:

* Practical implementation of RAG systems
* Vector search with Qdrant
* LLM integration using Gemini
* Real-world chatbot deployment via Telegram

---

## 🔮 Future Improvements

* Multi-document and multi-source support
* Better chunking strategies
* Streaming responses
* Dockerized production deployment
* Improved prompt grounding

---

💡 **Note:**
Document ingestion and embedding are intentionally handled as a separate offline step, reflecting how production RAG systems are typically designed.
