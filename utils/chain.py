"""
utils/chain.py
──────────────
Sets up the RAG (Retrieval-Augmented Generation) chain.

How the chain works:
  User question
      │
      ▼
  Retriever ──→ finds top-k relevant chunks from FAISS
      │
      ▼
  Prompt ──→ combines chunks + question into a message
      │
      ▼
  Ollama LLM ──→ generates an answer using the context
      │
      ▼
  Answer (string)
"""

from typing import List, Tuple

from langchain_ollama import ChatOllama
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.output_parsers import StrOutputParser
from langchain_core.messages import HumanMessage, AIMessage, BaseMessage
from langchain_core.documents import Document

from config import OLLAMA_MODEL, OLLAMA_BASE_URL, OLLAMA_TEMPERATURE, SYSTEM_PROMPT


def get_llm() -> ChatOllama:
    """
    Create and return the Ollama LLM instance.

    ChatOllama connects to the locally running Ollama server.
    Make sure Ollama is running before calling this.

    Returns:
        ChatOllama instance.
    """
    llm = ChatOllama(
        model=OLLAMA_MODEL,
        base_url=OLLAMA_BASE_URL,
        temperature=OLLAMA_TEMPERATURE,
    )
    return llm


def format_context(docs: List[Document]) -> str:
    """
    Combine multiple document chunks into a single context string.

    Each chunk gets a label showing which page it came from,
    so the LLM knows the source of each piece of information.

    Args:
        docs: List of Document chunks from the retriever.

    Returns:
        A formatted string with all chunks combined.
    """
    parts = []
    for i, doc in enumerate(docs, start=1):
        page = doc.metadata.get("page", "?")
        source = doc.metadata.get("source", "document")
        parts.append(
            f"[Chunk {i} — Page {page + 1 if isinstance(page, int) else page}]\n"
            f"{doc.page_content.strip()}"
        )
    return "\n\n".join(parts)


def build_prompt() -> ChatPromptTemplate:
    """
    Build the chat prompt template.

    The prompt has three parts:
    1. System message — tells the LLM how to behave
    2. Chat history — previous messages in the conversation
    3. Human message — the current question

    Returns:
        ChatPromptTemplate instance.
    """
    prompt = ChatPromptTemplate.from_messages([
        # System: instructions + document context
        ("system", SYSTEM_PROMPT),
        # History: previous turns of the conversation
        MessagesPlaceholder(variable_name="chat_history"),
        # Human: the current question
        ("human", "{question}"),
    ])
    return prompt


def get_answer(
    question: str,
    retriever,
    llm: ChatOllama,
    chat_history: List[BaseMessage],
) -> Tuple[str, List[Document]]:
    """
    The main function — takes a question and returns an answer.

    Steps:
      1. Use the retriever to find relevant document chunks.
      2. Format those chunks into a context string.
      3. Build the prompt with context + history + question.
      4. Call the LLM and get the answer.
      5. Return the answer AND the source chunks (for citation).

    Args:
        question:     The user's question string.
        retriever:    The FAISS retriever.
        llm:          The Ollama LLM instance.
        chat_history: List of previous HumanMessage / AIMessage objects.

    Returns:
        Tuple of (answer string, list of source Document chunks).
    """
    # Step 1: Find the most relevant chunks for this question
    source_docs = retriever.invoke(question)

    # Step 2: Combine chunks into one context string
    context = format_context(source_docs)

    # Step 3: Build the full prompt
    prompt = build_prompt()

    # Step 4: Create the chain  →  prompt | LLM | parser
    chain = prompt | llm | StrOutputParser()

    # Step 5: Call the chain
    answer = chain.invoke({
        "context": context,
        "chat_history": chat_history,
        "question": question,
    })

    return answer, source_docs
