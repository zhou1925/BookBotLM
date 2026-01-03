import os
from fastapi import FastAPI, Request
import requests
import google.generativeai as genai
from qdrant_client import QdrantClient

from dotenv import load_dotenv

load_dotenv()

# ===== CONFIGURACIÓN =====
TELEGRAM_TOKEN = os.getenv("TELEGRAM_TOKEN")
TELEGRAM_API_URL = f"https://api.telegram.org/bot{TELEGRAM_TOKEN}"

genai.configure(api_key=os.getenv("GEMINI_API_KEY"))

qdrant_client = QdrantClient(
    url=os.getenv("QDRANT_DB_URL"),
    api_key=os.getenv("QDRANT_API_KEY")),
)

COLLECTION_NAME = "chat_collection"

def generate_embedding_gemini(text: str):
    result = genai.embed_content(model="models/text-embedding-004", content=text)
    return result['embedding']

def retrieve_context(query: str, limit: int = 6):
    query_embedding = generate_embedding_gemini(query)
    search_result = qdrant_client.query_points(
        collection_name=COLLECTION_NAME,
        query=query_embedding,
        with_payload=True,
        limit=limit
    ).points
    return [hit.payload['text'] for hit in search_result] if search_result else []

def generate_response_with_gemini(query: str):
    context = retrieve_context(query)
    context_text = " ".join(context)
    full_prompt = f"Context: {context_text}\n\nQuestion: {query}\n\nResponse:"
    model = genai.GenerativeModel('gemini-2.5-flash-lite')
    response = model.generate_content(full_prompt)
    return response.text

# ===== FASTAPI =====
app = FastAPI()

@app.get("/chat")
def chat(query: str):
    response = generate_response_with_gemini(query)
    return {"question": query, "response": response}

@app.post("/telegram")
async def telegram_webhook(req: Request):
    data = await req.json()
    print(data)

    if "message" in data:
        chat_id = data["message"]["chat"]["id"]
        text = data["message"].get("text", "")

        if text:
            response = generate_response_with_gemini(text)
            send_message(chat_id, response)

    return {"ok": True}

def send_message(chat_id, text):
    url = f"{TELEGRAM_API_URL}/sendMessage"
    payload = {"chat_id": chat_id, "text": text}
    requests.post(url, json=payload)
