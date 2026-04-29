"""
utils/loader.py
───────────────
Handles loading PDF files and splitting them into chunks.

Why do we split?
  A PDF can be 100+ pages. The LLM can't read all of it at once.
  We split it into small overlapping chunks, then search for
  only the relevant ones when a question is asked.
"""

import os
from typing import List

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document

from config import CHUNK_SIZE, CHUNK_OVERLAP


def load_pdf(pdf_path: str) -> List[Document]:
    """
    Load a PDF file and return a list of Document objects.
    Each Document contains the text of one page + metadata
    (source filename, page number).

    Args:
        pdf_path: Full path to the PDF file.

    Returns:
        List of Document objects, one per page.

    Raises:
        FileNotFoundError: If the PDF file does not exist.
    """
    if not os.path.exists(pdf_path):
        raise FileNotFoundError(f"PDF not found: {pdf_path}")

    loader = PyPDFLoader(pdf_path)
    pages = loader.load()

    return pages


def split_documents(documents: List[Document]) -> List[Document]:
    """
    Split a list of Documents into smaller chunks.

    RecursiveCharacterTextSplitter tries to split on:
      1. Paragraphs (double newlines)
      2. Sentences (single newlines)
      3. Spaces
      4. Individual characters (last resort)

    This keeps sentences intact wherever possible.

    Args:
        documents: List of full-page Documents from load_pdf().

    Returns:
        List of smaller Document chunks, each with inherited metadata.
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        # These separators are tried in order — paragraph first, then sentence, etc.
        separators=["\n\n", "\n", ". ", " ", ""],
    )

    chunks = splitter.split_documents(documents)
    return chunks


def load_and_split(pdf_path: str) -> List[Document]:
    """
    Convenience function: load a PDF and split it in one step.

    Args:
        pdf_path: Full path to the PDF file.

    Returns:
        List of Document chunks ready to be embedded.
    """
    pages = load_pdf(pdf_path)
    chunks = split_documents(pages)
    return chunks
