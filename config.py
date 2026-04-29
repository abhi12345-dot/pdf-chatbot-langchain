"""
config.py
─────────
All settings for the PDF Chatbot live here.
Change values here — no need to hunt through multiple files.
"""

import os
from dotenv import load_dotenv

# Load values from .env file (if it exists)
load_dotenv()


# ── Ollama (Local LLM) ────────────────────────────────────────────────────────

# URL where Ollama is running — default is localhost
OLLAMA_BASE_URL: str = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")

# The model to use for answering questions
# Make sure you have pulled it first:  ollama pull llama3

OLLAMA_MODEL: str = os.getenv("OLLAMA_MODEL", "qwen2.5:14b")
# Controls creativity: 0 = factual/precise, 1 = creative/random
# For a Q&A chatbot, 0.2 is ideal — mostly factual with slight variation
OLLAMA_TEMPERATURE: float = 0.2


# ── Embeddings (converts text → numbers for search) ──────────────────────────

# Free model from HuggingFace — downloads automatically on first run (~90 MB)
EMBEDDING_MODEL: str = os.getenv("EMBEDDING_MODEL", "all-MiniLM-L6-v2")


# ── Document Splitting ────────────────────────────────────────────────────────

# How many characters per chunk (500–1000 works well for most documents)
CHUNK_SIZE: int = int(os.getenv("CHUNK_SIZE", "600"))

# How many characters to overlap between chunks
# This prevents losing context at the boundary between two chunks
CHUNK_OVERLAP: int = int(os.getenv("CHUNK_OVERLAP", "60"))


# ── Retriever (how many chunks to fetch per question) ────────────────────────

# k=4 means: find the 4 most relevant chunks and give them to the LLM
RETRIEVER_TOP_K: int = int(os.getenv("RETRIEVER_TOP_K", "4"))


# ── File Paths ────────────────────────────────────────────────────────────────

# Folder where you put your PDF files
PDF_DIR: str = "pdfs"

# Folder where the FAISS index is saved after running ingest.py
VECTORSTORE_DIR: str = "vectorstore"


# ── System Prompt (instructions given to the AI) ─────────────────────────────

SYSTEM_PROMPT: str = """You are a helpful assistant that answers questions based on the provided document context.

Rules you must follow:
1. Answer ONLY using the information in the context below.
2. If the answer is not in the context, say: "I don't have that information in the document."
3. Be clear, concise, and accurate.
4. If the question is ambiguous, ask for clarification.
5. Always be polite and professional.

Context from the document:
{context}"""
