"""
ingest.py
──────────
Run this script ONCE to load your PDF and build the search index.

What this script does:
  1. Loads your PDF file page by page.
  2. Splits all pages into small overlapping chunks.
  3. Converts each chunk into a vector (list of numbers).
  4. Saves all vectors to a FAISS index on disk.

After running this, start the chatbot with:  python app.py

Usage:
  python ingest.py --pdf pdfs/your_file.pdf

Options:
  --pdf   Path to the PDF file (required)
  --help  Show this help message
"""

import argparse
import sys
import time

from rich.console import Console
from rich.panel import Panel
from rich.progress import Progress, SpinnerColumn, TextColumn, BarColumn
from rich.text import Text
from rich import print as rprint

from utils.loader import load_pdf, split_documents
from utils.vectorstore import build_vectorstore, save_vectorstore

console = Console()


def parse_args():
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Ingest a PDF into the vector store.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument(
        "--pdf",
        required=True,
        help="Path to the PDF file. Example: pdfs/handbook.pdf",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    pdf_path = args.pdf

    console.print(Panel.fit(
        "[bold blue]PDF Chatbot — Ingestion[/bold blue]\n"
        "[dim]Loading and indexing your PDF...[/dim]",
        border_style="blue",
    ))
    console.print()

    start_time = time.time()

    # ── Step 1: Load PDF ──────────────────────────────────────────
    with console.status("[bold cyan]Step 1/3  Loading PDF...[/bold cyan]"):
        try:
            pages = load_pdf(pdf_path)
        except FileNotFoundError as e:
            console.print(f"[bold red]Error:[/bold red] {e}")
            sys.exit(1)

    console.print(f"[green]✓[/green] Loaded [bold]{len(pages)}[/bold] pages from [cyan]{pdf_path}[/cyan]")

    # ── Step 2: Split into chunks ─────────────────────────────────
    with console.status("[bold cyan]Step 2/3  Splitting into chunks...[/bold cyan]"):
        chunks = split_documents(pages)

    console.print(
        f"[green]✓[/green] Created [bold]{len(chunks)}[/bold] chunks  "
        f"[dim](from {len(pages)} pages)[/dim]"
    )

    # Show a sample chunk so the user can verify it looks right
    if chunks:
        console.print()
        console.print("[dim]Sample chunk (first one):[/dim]")
        console.print(Panel(
            chunks[0].page_content[:300] + ("..." if len(chunks[0].page_content) > 300 else ""),
            title="[dim]Chunk 1[/dim]",
            border_style="dim",
        ))

    # ── Step 3: Build and save vector store ───────────────────────
    console.print()
    console.print("[bold cyan]Step 3/3  Building vector store (this may take a moment)...[/bold cyan]")
    console.print("[dim]  Downloading embedding model on first run (~90 MB) — this is a one-time download.[/dim]")
    console.print()

    with console.status("[bold cyan]  Embedding chunks and building FAISS index...[/bold cyan]"):
        vectorstore = build_vectorstore(chunks)
        save_vectorstore(vectorstore)

    elapsed = time.time() - start_time

    console.print(f"[green]✓[/green] Vector store saved to [cyan]vectorstore/[/cyan]")
    console.print()
    console.print(Panel.fit(
        f"[bold green] Ingestion complete![/bold green]\n\n"
        f"  Pages loaded   : [bold]{len(pages)}[/bold]\n"
        f"  Chunks created : [bold]{len(chunks)}[/bold]\n"
        f"  Time taken     : [bold]{elapsed:.1f}s[/bold]\n\n"
        f"[dim]Now start the chatbot:[/dim]  [bold cyan]python app.py[/bold cyan]",
        border_style="green",
    ))


if __name__ == "__main__":
    main()
