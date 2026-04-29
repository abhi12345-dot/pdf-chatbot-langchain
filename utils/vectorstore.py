"""
utils/vectorstore.py
─────────────────────
Handles creating, saving, and loading the FAISS vector store.

What is a vector store?
  Each text chunk is converted to a list of numbers (a "vector")
  that represents its meaning. When you ask a question, your
  question is also converted to a vector, and we find the chunks
  whose vectors are most similar — i.e., most relevant.

FAISS (by Meta) is a fast in-memory vector search library.
We save it to disk so we don't have to rebuild it every time.
"""

import os
from typing import List

from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.documents import Document

from config import EMBEDDING_MODEL, VECTORSTORE_DIR, RETRIEVER_TOP_K


def get_embeddings() -> HuggingFaceEmbeddings:
    """
    Create and return the embedding model.

    This model converts text into vectors (lists of numbers).
    It downloads automatically on first use (~90 MB) and
    runs entirely on your machine — no internet needed after that.

    Returns:
        HuggingFaceEmbeddings instance.
    """
    embeddings = HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL,
        # Run on CPU — works on all machines without a GPU
        model_kwargs={"device": "cpu"},
        # Normalize vectors for consistent similarity scoring
        encode_kwargs={"normalize_embeddings": True},
    )
    return embeddings


def build_vectorstore(chunks: List[Document]) -> FAISS:
    """
    Convert document chunks into vectors and store them in FAISS.

    This is the most time-consuming step — each chunk must be
    converted to a vector. For a 50-page PDF it takes ~10-30 seconds.

    Args:
        chunks: List of Document chunks from the text splitter.

    Returns:
        A FAISS vectorstore object ready for searching.
    """
    embeddings = get_embeddings()
    vectorstore = FAISS.from_documents(chunks, embeddings)
    return vectorstore


def save_vectorstore(vectorstore: FAISS) -> None:
    """
    Save the FAISS vector store to disk.

    Saves to the VECTORSTORE_DIR folder (default: ./vectorstore/).
    Next time you start the app, load it with load_vectorstore()
    instead of rebuilding from scratch.

    Args:
        vectorstore: The FAISS vectorstore to save.
    """
    os.makedirs(VECTORSTORE_DIR, exist_ok=True)
    vectorstore.save_local(VECTORSTORE_DIR)


def load_vectorstore() -> FAISS:
    """
    Load a previously saved FAISS vector store from disk.

    Args:
        None

    Returns:
        A FAISS vectorstore object ready for searching.

    Raises:
        FileNotFoundError: If no vectorstore has been saved yet.
                           Run ingest.py first.
    """
    index_file = os.path.join(VECTORSTORE_DIR, "index.faiss")

    if not os.path.exists(index_file):
        raise FileNotFoundError(
            "No vector store found.\n"
            "Please run:  python ingest.py --pdf pdfs/your_file.pdf"
        )

    embeddings = get_embeddings()

    vectorstore = FAISS.load_local(
        VECTORSTORE_DIR,
        embeddings,
        # Required by LangChain for security — we trust our own saved files
        allow_dangerous_deserialization=True,
    )
    return vectorstore


def get_retriever(vectorstore: FAISS):
    """
    Create a retriever from the vector store.

    A retriever is a simple interface: give it a question (string),
    and it returns the k most relevant Document chunks.

    Args:
        vectorstore: The FAISS vectorstore.

    Returns:
        A retriever object.
    """
    retriever = vectorstore.as_retriever(
        search_type="similarity",
        search_kwargs={"k": RETRIEVER_TOP_K},
    )
    return retriever


def vectorstore_exists() -> bool:
    """Check if a saved vector store exists on disk."""
    return os.path.exists(os.path.join(VECTORSTORE_DIR, "index.faiss"))
