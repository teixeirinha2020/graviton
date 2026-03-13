# Graviton Architecture

## System Overview

Graviton is a layered perception-memory-reasoning stack for egocentric AI assistance.

```
┌─────────────────────────────────────────────┐
│  Layer F: Policy & Interaction Manager       │  Phase 4+
│  When to speak, overlay, vibrate, stay quiet │
├─────────────────────────────────────────────┤
│  Layer E: Reasoning & Planner               │  Phase 4+
│  LLM controller, QA, tool use, planning     │
├─────────────────────────────────────────────┤
│  Layer D: World-State Model                 │  Phase 3+
│  Latent belief state, prediction, dynamics  │
├─────────────────────────────────────────────┤
│  Layer C: Memory                            │  Phase 1+
│  Episodic, semantic, spatial memory + retrieval│
├─────────────────────────────────────────────┤
│  Layer B: Perception                        │  Phase 0
│  Detection, OCR, ASR, embeddings, faces     │
├─────────────────────────────────────────────┤
│  Layer A: Sensor Ingestion                  │  Phase 2+
│  RGB, audio, IMU, GPS from glasses/phone    │
├─────────────────────────────────────────────┤
│  Layer G: Safety & Governance (cross-cutting)│  All phases
│  Consent, PII filters, retention, audit     │
└─────────────────────────────────────────────┘
```

## Data Flow (Phase 0)

```
Video File
    │
    ├── extract_frames (2 FPS) ──► YOLO ──► detections ──► EventStore (SQLite)
    │                             ──► OCR  ──► text       ──► EventStore
    │                             ──► CLIP ──► embeddings ──► VectorMemory (Chroma)
    │
    └── extract_audio ──► Whisper ──► transcript segments ──► EventStore
```

## Key Design Decisions

1. **Modular over monolithic**: Each perception model is a separate wrapper. Easy to swap, upgrade, or disable.
2. **Pretrained first**: No custom training in Phase 0. Use the best available open-source models.
3. **Dual storage**: SQLite for structured queries (by type, label, time) + ChromaDB for semantic similarity search.
4. **Privacy by design**: Safety module is not optional. Consent registry and PII filters active from day one.

## Runtime Split (Phase 2+)

| Location | Components | Latency Budget |
|----------|-----------|----------------|
| Glasses  | Sensors, wake-word, LED indicator | <10ms |
| Phone    | Perception, memory cache, orchestration | <500ms |
| Cloud    | Heavy reasoning, training, long-term memory | <2s |
