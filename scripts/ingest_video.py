#!/usr/bin/env python3
"""
Graviton Video Ingestion Pipeline (Phase 0)

Usage:
    python scripts/ingest_video.py path/to/video.mp4

Processes a video through:
    1. Frame extraction (2 FPS)
    2. Object detection (YOLOv8)
    3. OCR text extraction
    4. Speech transcription (Whisper)
    5. CLIP embedding generation
    6. Storage in SQLite + ChromaDB
"""

import sys
import json
import time
from pathlib import Path
from rich.console import Console
from rich.progress import Progress, SpinnerColumn, TextColumn, BarColumn, TimeRemainingColumn
from rich.table import Table

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from graviton.ingest.video import extract_frames, extract_audio
from graviton.perception.detector import Detector, Detection
from graviton.perception.ocr import OCREngine
from graviton.perception.asr import ASREngine
from graviton.perception.embedder import Embedder
from graviton.memory.store import EventStore, Event
from graviton.memory.vectors import VectorMemory

console = Console()


def main(video_path: str):
    video = Path(video_path)
    if not video.exists():
        console.print(f"[red]Error: Video not found: {video_path}[/red]")
        sys.exit(1)

    console.print(f"\n[bold blue]Graviton Video Ingestion[/bold blue]")
    console.print(f"Processing: {video.name}\n")

    # Initialize components
    console.print("[dim]Loading models...[/dim]")
    t0 = time.time()

    detector = Detector(model_name="yolov8m.pt", confidence=0.4)
    ocr = OCREngine(languages=["en"])
    embedder = Embedder()
    store = EventStore()
    vectors = VectorMemory()

    console.print(f"[dim]Models loaded in {time.time() - t0:.1f}s[/dim]\n")

    # Step 1: Extract and process frames
    console.print("[bold]Step 1/4: Extracting and analyzing frames...[/bold]")
    all_events = []
    all_embeddings = []
    frame_count = 0

    for frame in extract_frames(video, fps=2.0):
        frame_count += 1

        # Object detection
        detections = detector.detect(frame.image, timestamp=frame.timestamp)
        for det in detections:
            event = Event(
                timestamp=frame.timestamp,
                event_type="detection",
                label=det.label,
                confidence=det.confidence,
                bbox=json.dumps(det.bbox),
                source_video=str(video),
            )
            all_events.append(event)

        # OCR
        texts = ocr.extract(frame.image, timestamp=frame.timestamp)
        for t in texts:
            event = Event(
                timestamp=frame.timestamp,
                event_type="text",
                label=t.text,
                confidence=t.confidence,
                source_video=str(video),
            )
            all_events.append(event)

        # Scene embedding
        emb = embedder.embed_image(frame.image)
        all_embeddings.append({
            "embedding": emb,
            "timestamp": frame.timestamp,
            "frame_idx": frame.frame_idx,
        })

        if frame_count % 10 == 0:
            console.print(f"  Processed {frame_count} frames, {len(all_events)} events found...")

    console.print(f"  [green]Done:[/green] {frame_count} frames, {len(all_events)} events\n")

    # Step 2: Transcribe audio
    console.print("[bold]Step 2/4: Transcribing audio...[/bold]")
    try:
        audio_path = Path("data/processed") / f"{video.stem}_audio.wav"
        extract_audio(video, audio_path)
        asr = ASREngine(model_name="base")
        segments = asr.transcribe(audio_path)

        for seg in segments:
            event = Event(
                timestamp=seg.start,
                event_type="speech",
                label=seg.text,
                confidence=1.0,
                metadata=json.dumps({"end": seg.end, "language": seg.language}),
                source_video=str(video),
            )
            all_events.append(event)

        console.print(f"  [green]Done:[/green] {len(segments)} speech segments\n")
    except Exception as e:
        console.print(f"  [yellow]Warning: Audio extraction failed: {e}[/yellow]\n")

    # Step 3: Store events
    console.print("[bold]Step 3/4: Storing events...[/bold]")
    store.add_events_batch(all_events)
    console.print(f"  [green]Done:[/green] {len(all_events)} events stored in SQLite\n")

    # Step 4: Store embeddings
    console.print("[bold]Step 4/4: Indexing embeddings...[/bold]")
    for emb_data in all_embeddings:
        doc_id = f"{video.stem}_frame_{emb_data['frame_idx']}"
        vectors.add(
            embedding=emb_data["embedding"],
            doc_id=doc_id,
            metadata={
                "timestamp": emb_data["timestamp"],
                "source": str(video),
                "frame_idx": emb_data["frame_idx"],
            },
            document=f"Frame at {emb_data['timestamp']:.1f}s from {video.name}",
        )
    console.print(f"  [green]Done:[/green] {len(all_embeddings)} embeddings indexed\n")

    # Summary
    summary = store.get_summary()
    table = Table(title="Ingestion Summary")
    table.add_column("Metric", style="cyan")
    table.add_column("Value", style="green")
    table.add_row("Video", video.name)
    table.add_row("Frames processed", str(frame_count))
    table.add_row("Total events", str(summary["total_events"]))
    for etype, count in summary["by_type"].items():
        table.add_row(f"  {etype}", str(count))
    table.add_row("Embeddings indexed", str(vectors.count()))
    console.print(table)

    console.print("\n[bold green]Ingestion complete![/bold green]")
    console.print("Run: [cyan]python scripts/query.py \"what did I see?\"[/cyan]\n")

    store.close()


if __name__ == "__main__":
    if len(sys.argv) < 2:
        console.print("[red]Usage: python scripts/ingest_video.py <video_path>[/red]")
        sys.exit(1)
    main(sys.argv[1])
