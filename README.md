# Graviton — Wearable World Model

A wearable AI assistant that perceives what matters now, remembers what matters later, and predicts what will likely happen next.

## Vision

Build an egocentric AI assistant embedded in smart glasses that understands the visual world, maintains long-term memory, and provides proactive contextual assistance — like Jarvis, but built incrementally from working prototypes.

**Strategy:** Assistant first → World model second → Full agent third.

## Current Phase: Phase 0 — Desktop Video Analyzer

A CLI tool that processes egocentric video through pretrained models (detection, OCR, ASR), stores structured events in a database, and answers simple queries about what was seen and heard.

## Quick Start

```bash
# Clone and setup
git clone https://github.com/teixeirinha2020/graviton.git
cd graviton
python -m venv .venv
source .venv/bin/activate  # or .venv\Scripts\activate on Windows
pip install -e ".[dev]"

# Process a video
python scripts/ingest_video.py path/to/video.mp4

# Query what was seen
python scripts/query.py "what objects did I see?"
```

## Project Structure

```
graviton/
├── src/graviton/
│   ├── ingest/          ← Video/audio ingestion
│   ├── perception/      ← Pretrained model wrappers (YOLO, CLIP, Whisper, OCR)
│   ├── memory/          ← Event store, vector DB, retrieval
│   ├── world_model/     ← Latent dynamics model (Phase 3+)
│   ├── reasoning/       ← LLM controller, QA (Phase 4+)
│   ├── policy/          ← Interaction manager (Phase 4+)
│   └── safety/          ← Privacy filters, consent, governance
├── scripts/             ← CLI entry points
├── tests/               ← Unit and integration tests
├── notebooks/           ← Exploration and experiments
├── data/                ← Raw, processed, and benchmark data
├── configs/             ← Model and system configuration
└── docs/                ← Architecture docs, field test logs
```

## Architecture

The system is a layered stack:

| Layer | Responsibility | Phase |
|-------|---------------|-------|
| **A: Sensors** | Capture RGB, audio, IMU, GPS | Phase 2 |
| **B: Perception** | Detect objects, text, speech, faces, scenes | Phase 0 |
| **C: Memory** | Store and retrieve episodic memories | Phase 1 |
| **D: World State** | Maintain latent belief, predict future | Phase 3 |
| **E: Reasoning** | Answer questions, explain, decide | Phase 4 |
| **F: Policy** | When to speak, show overlays, stay quiet | Phase 4 |
| **G: Safety** | Privacy, consent, audit, uncertainty | All |

## Tech Stack (Phase 0)

- **Language:** Python 3.11+
- **Detection:** YOLOv8 (Ultralytics)
- **OCR:** EasyOCR
- **ASR:** OpenAI Whisper
- **Embeddings:** CLIP (ViT-B/32)
- **Storage:** SQLite + ChromaDB
- **Framework:** PyTorch

## Roadmap

- [x] Define architecture and repo structure
- [ ] **Phase 0:** Desktop CLI video analyzer (Weeks 1–4)
- [ ] **Phase 1:** Memory & retrieval system (Weeks 5–8)
- [ ] **Phase 2:** Live glasses → phone pipeline (Weeks 9–14)
- [ ] **Phase 3:** Latent world-state model (Weeks 15–22)
- [ ] **Phase 4:** Assistant planner + tool use (Weeks 23–30)
- [ ] **Phase 5:** Product v1 + team (Weeks 31–40+)

## License

MIT
