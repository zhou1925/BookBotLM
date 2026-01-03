import os
import uuid
import fitz  # PyMuPDF for PDF
import google.generativeai as genai

from dotenv import load_dotenv
from qdrant_client import QdrantClient
from qdrant_client.models import PointStruct

# ======================
# Load environment variables
# ======================
load_dotenv()

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
QDRANT_URL = os.getenv("QDRANT_DB_URL")
QDRANT_API_KEY = os.getenv("QDRANT_API_KEY")

COLLECTION_NAME = "chat_collection"
EMBEDDING_MODEL = "models/text-embedding-004"

# ======================
# Initialize clients
# ======================
genai.configure(api_key=GEMINI_API_KEY)

qdrant_client = QdrantClient(
    url=QDRANT_URL,
    api_key=QDRANT_API_KEY,
)

# ======================
# Text utilities
# ======================
def split_text(text: str, max_words: int = 500) -> list[str]:
    """
    Split text into chunks of up to `max_words` words.
    """
    words = text.split()
    return [
        " ".join(words[i:i + max_words])
        for i in range(0, len(words), max_words)
    ]

def extract_text_from_pdf(pdf_path: str) -> str:
    """
    Extract raw text from a PDF file using PyMuPDF.
    """
    text = ""
    doc = fitz.open(pdf_path)
    for page in doc:
        text += page.get_text()
    return text

# ======================
# Embedding utilities
# ======================
def generate_embedding(text: str) -> list[float]:
    """
    Generate an embedding for the given text using Gemini.
    """
    result = genai.embed_content(
        model=EMBEDDING_MODEL,
        content=text
    )
    return result["embedding"]

# ======================
# Ingestion / Indexing
# ======================
def add_text_source(source_name: str, full_text: str) -> None:
    """
    Split, embed, and store text chunks in Qdrant with UUIDs as IDs.
    """
    fragments = split_text(full_text)
    points = []

    for fragment in fragments:
        embedding = generate_embedding(fragment)
        points.append(
            PointStruct(
                id=str(uuid.uuid4()),
                vector=embedding,
                payload={"text": fragment, "source": source_name}
            )
        )

    qdrant_client.upsert(
        collection_name=COLLECTION_NAME,
        points=points
    )

    print(f"✅ Source '{source_name}' indexed ({len(points)} chunks)")

# ======================
# Example usage
# ======================
if __name__ == "__main__":
    # Example: ingest a PDF
    pdf_path = "my-book.pdf"
    pdf_text = extract_text_from_pdf(pdf_path)
    add_text_source("my book", pdf_text)

    print("✅ Embedding pipeline completed successfully!")
