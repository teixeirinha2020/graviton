#!/usr/bin/env python3
"""
Graviton Query Interface (Phase 0)

Usage:
    python scripts/query.py "what objects did I see?"
    python scripts/query.py "where are my keys?"
    python scripts/query.py --type detection --label person
    python scripts/query.py --summary
"""

import sys
import argparse
from pathlib import Path
from rich.console import Console
from rich.table import Table

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from graviton.memory.store import EventStore
from graviton.memory.vectors import VectorMemory
from graviton.perception.embedder import Embedder
from graviton.memory.retrieval import Retriever

console = Console()


def semantic_query(retriever: Retriever, question: str, top_k: int = 5):
    """Run a natural language query using semantic search."""
    console.print(f"\n[bold blue]Query:[/bold blue] {question}\n")

    results = retriever.query(question, top_k=top_k)

    if not results:
        console.print("[yellow]No results found.[/yellow]")
        return

    table = Table(title=f"Top {len(results)} Results")
    table.add_column("#", style="dim", width=3)
    table.add_column("Score", style="cyan", width=8)
    table.add_column("Timestamp", style="green", width=10)
    table.add_column("Description", style="white")

    for i, r in enumerate(results, 1):
        score = f"{1 - r['distance']:.3f}" if r['distance'] is not None else "N/A"
        ts = f"{r['metadata'].get('timestamp', 0):.1f}s"
        table.add_row(str(i), score, ts, r["document"])

    console.print(table)


def structured_query(store: EventStore, event_type: str = None, label: str = None):
    """Run a structured search on the event store."""
    console.print(f"\n[bold blue]Structured Search[/bold blue]")
    if event_type:
        console.print(f"  Type: {event_type}")
    if label:
        console.print(f"  Label: {label}")
    console.print()

    events = store.search(event_type=event_type, label=label, limit=20)

    if not events:
        console.print("[yellow]No events found.[/yellow]")
        return

    table = Table(title=f"Found {len(events)} Events")
    table.add_column("Time", style="green", width=8)
    table.add_column("Type", style="cyan", width=12)
    table.add_column("Label", style="white")
    table.add_column("Conf", style="dim", width=6)

    for e in events:
        table.add_row(
            f"{e.timestamp:.1f}s",
            e.event_type,
            e.label[:60],
            f"{e.confidence:.2f}",
        )

    console.print(table)


def show_summary(store: EventStore, vectors: VectorMemory):
    """Show a summary of stored data."""
    summary = store.get_summary()

    table = Table(title="Graviton Memory Summary")
    table.add_column("Metric", style="cyan")
    table.add_column("Value", style="green")
    table.add_row("Total events", str(summary["total_events"]))
    for etype, count in summary["by_type"].items():
        table.add_row(f"  {etype}", str(count))
    table.add_row("Vector embeddings", str(vectors.count()))
    console.print(table)


def main():
    parser = argparse.ArgumentParser(description="Graviton Query Interface")
    parser.add_argument("question", nargs="?", help="Natural language question")
    parser.add_argument("--type", dest="event_type", help="Filter by event type")
    parser.add_argument("--label", help="Filter by label")
    parser.add_argument("--top-k", type=int, default=5, help="Number of results")
    parser.add_argument("--summary", action="store_true", help="Show memory summary")
    args = parser.parse_args()

    store = EventStore()
    vectors = VectorMemory()

    if args.summary:
        show_summary(store, vectors)
    elif args.event_type or args.label:
        structured_query(store, args.event_type, args.label)
    elif args.question:
        embedder = Embedder()
        retriever = Retriever(store, vectors, embedder)
        semantic_query(retriever, args.question, top_k=args.top_k)
    else:
        parser.print_help()

    store.close()


if __name__ == "__main__":
    main()
