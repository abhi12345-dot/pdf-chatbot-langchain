"""
app.py
───────
The main chatbot — run this after ingesting your PDF.

Usage:
  python app.py

Commands inside the chat:
  quit     → Exit
  clear    → Clear conversation history
  sources  → Show sources from the last answer
  help     → Show available commands
"""

import sys
import time

from rich.console import Console
from rich.panel import Panel
from rich.markdown import Markdown
from rich.table import Table
from rich.text import Text
from rich.rule import Rule
from rich import print as rprint

from langchain_core.messages import HumanMessage, AIMessage

from config import OLLAMA_MODEL, OLLAMA_BASE_URL
from utils.vectorstore import load_vectorstore, get_retriever, vectorstore_exists
from utils.chain import get_llm, get_answer

console = Console()

# Stores the source documents from the last answer
# so the user can type "sources" to see them
_last_sources = []


def print_welcome():
    """Print the welcome banner."""
    console.print()
    console.print(Panel.fit(
        "[bold blue]📄 PDF Chatbot[/bold blue]\n"
        f"[dim]Model: [cyan]{OLLAMA_MODEL}[/cyan]  |  "
        f"Server: [cyan]{OLLAMA_BASE_URL}[/cyan][/dim]\n\n"
        "[dim]Commands: [bold]quit[/bold] · [bold]clear[/bold] · "
        "[bold]sources[/bold] · [bold]help[/bold][/dim]",
        border_style="blue",
        padding=(1, 2),
    ))
    console.print()


def print_help():
    """Print the help table."""
    table = Table(title="Available Commands", border_style="dim", show_header=True)
    table.add_column("Command", style="bold cyan", width=12)
    table.add_column("What it does", style="white")
    table.add_row("quit",    "Exit the chatbot")
    table.add_row("clear",   "Clear conversation history (start fresh)")
    table.add_row("sources", "Show the document chunks used in the last answer")
    table.add_row("help",    "Show this help message")
    console.print(table)
    console.print()


def print_sources(sources):
    """Print the source document chunks used in the last answer."""
    if not sources:
        console.print("[dim]No sources available yet — ask a question first.[/dim]\n")
        return

    console.print(Rule("[dim]Sources used in last answer[/dim]", style="dim"))
    for i, doc in enumerate(sources, start=1):
        page = doc.metadata.get("page", "?")
        source = doc.metadata.get("source", "document")
        page_display = page + 1 if isinstance(page, int) else page
        console.print(Panel(
            doc.page_content.strip(),
            title=f"[dim]Chunk {i}  —  Page {page_display}[/dim]",
            border_style="dim",
            padding=(0, 1),
        ))
    console.print()


def check_ollama(llm) -> bool:
    """
    Test if Ollama is running and the model is available.
    Returns True if OK, False if there is a problem.
    """
    try:
        # Send a tiny test message to check the connection
        llm.invoke("hi")
        return True
    except Exception as e:
        console.print(f"\n[bold red]Actual Error:[/bold red] {repr(e)}\n")
        error_msg = str(e).lower()
        if "connection refused" in error_msg or "connect" in error_msg:
            console.print(Panel(
                "[bold red]Cannot connect to Ollama.[/bold red]\n\n"
                "Ollama does not appear to be running.\n\n"
                "Fix: Open a new terminal and run:\n"
                "[bold cyan]  ollama serve[/bold cyan]\n\n"
                "Then try again.",
                title="Connection Error",
                border_style="red",
            ))
        elif "not found" in error_msg or "model" in error_msg:
            console.print(Panel(
                f"[bold red]Model '{OLLAMA_MODEL}' not found.[/bold red]\n\n"
                f"Pull the model first:\n"
                f"[bold cyan]  ollama pull {OLLAMA_MODEL}[/bold cyan]\n\n"
                f"Or change OLLAMA_MODEL in config.py to a model you have.",
                title="Model Not Found",
                border_style="red",
            ))
        else:
            console.print(f"[bold red]Ollama error:[/bold red] {e}")
        return False


def main():
    global _last_sources

    print_welcome()

    # ── Check vector store ────────────────────────────────────────
    if not vectorstore_exists():
        console.print(Panel(
            "[bold yellow]No vector store found.[/bold yellow]\n\n"
            "You need to ingest a PDF first.\n\n"
            "Run:\n"
            "[bold cyan]  python ingest.py --pdf pdfs/your_file.pdf[/bold cyan]",
            title="Setup Required",
            border_style="yellow",
        ))
        sys.exit(1)

    # ── Load vector store ─────────────────────────────────────────
    with console.status("[bold cyan]Loading vector store...[/bold cyan]"):
        try:
            vectorstore = load_vectorstore()
            retriever = get_retriever(vectorstore)
        except Exception as e:
            console.print(f"[bold red]Failed to load vector store:[/bold red] {e}")
            sys.exit(1)

    console.print("[green]✓[/green] Vector store loaded successfully.\n")

    # ── Load LLM ──────────────────────────────────────────────────
    with console.status(f"[bold cyan]Connecting to Ollama ({OLLAMA_MODEL})...[/bold cyan]"):
        llm = get_llm()
        ok = check_ollama(llm)

    if not ok:
        sys.exit(1)

    console.print(f"[green]✓[/green] Connected to Ollama. Model: [bold cyan]{OLLAMA_MODEL}[/bold cyan]\n")
    console.print("[dim]Ready! Ask your first question.[/dim]\n")
    console.print(Rule(style="dim"))
    console.print()

    # ── Conversation history ──────────────────────────────────────
    # Stores HumanMessage and AIMessage objects.
    # Sent with every call so Claude remembers the conversation.
    chat_history = []

    # ── Main chat loop ────────────────────────────────────────────
    while True:
        try:
            # Get input from user
            user_input = console.input("[bold green]You:[/bold green] ").strip()
        except (KeyboardInterrupt, EOFError):
            # Handle Ctrl+C gracefully
            console.print("\n\n[dim]Goodbye![/dim]")
            break

        # Skip empty input
        if not user_input:
            continue

        # ── Handle special commands ────────────────────────────────
        command = user_input.lower()

        if command in ("quit", "exit", "q"):
            console.print("\n[dim]Goodbye! Thanks for using PDF Chatbot.[/dim]")
            break

        elif command == "clear":
            chat_history.clear()
            _last_sources = []
            console.print("[dim]✓ Conversation history cleared. Starting fresh.\n[/dim]")
            continue

        elif command == "sources":
            print_sources(_last_sources)
            continue

        elif command == "help":
            print_help()
            continue

        # ── Get answer from the RAG chain ──────────────────────────
        console.print()
        with console.status("[bold cyan]Thinking...[/bold cyan]", spinner="dots"):
            start = time.time()
            try:
                answer, sources = get_answer(
                    question=user_input,
                    retriever=retriever,
                    llm=llm,
                    chat_history=chat_history,
                )
                elapsed = time.time() - start
            except Exception as e:
                console.print(f"[bold red]Error getting answer:[/bold red] {e}\n")
                continue

        # Store sources for the "sources" command
        _last_sources = sources

        # ── Print the answer ───────────────────────────────────────
        console.print(f"[bold blue]Claude ({OLLAMA_MODEL}):[/bold blue]")
        console.print(Panel(
            Markdown(answer),
            border_style="blue",
            padding=(1, 2),
        ))
        console.print(
            f"[dim]  ⏱  {elapsed:.1f}s  |  "
            f"{len(sources)} source(s)  |  "
            f"type [bold]sources[/bold] to see them[/dim]\n"
        )

        # ── Update conversation history ────────────────────────────
        chat_history.append(HumanMessage(content=user_input))
        chat_history.append(AIMessage(content=answer))

        # Keep history to last 10 exchanges to avoid context overflow
        # (20 messages = 10 human + 10 AI)
        if len(chat_history) > 20:
            chat_history = chat_history[-20:]


if __name__ == "__main__":
    main()
