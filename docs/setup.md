# Setup Guide

## Prerequisites

- Python 3.11 or higher
- Git
- FFmpeg (for audio extraction): `sudo apt install ffmpeg` or `brew install ffmpeg`
- A GPU is recommended but not required (CUDA for NVIDIA, MPS for Apple Silicon)

## Installation

```bash
# 1. Clone the repository
git clone https://github.com/YOUR_USERNAME/graviton.git
cd graviton

# 2. Create a virtual environment
python -m venv .venv
source .venv/bin/activate  # Linux/Mac
# .venv\Scripts\activate   # Windows

# 3. Install the project and dependencies
pip install -e ".[dev]"

# 4. Copy and configure environment
cp .env.example .env
# Edit .env with your settings

# 5. Verify installation
python -c "from graviton.perception.detector import Detector; print('OK')"
```

## First Run

```bash
# Record a short video (or use any egocentric video)
# Then process it:
python scripts/ingest_video.py path/to/your/video.mp4

# Query what was found:
python scripts/query.py "what objects did I see?"
python scripts/query.py --summary
python scripts/query.py --type detection --label person
```

## Running Tests

```bash
pytest tests/ -v
```

## GPU Notes

- **NVIDIA**: Install PyTorch with CUDA: `pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121`
- **Apple Silicon**: PyTorch MPS support works automatically with standard install
- **CPU only**: Everything works, just slower. Start here if GPU setup is complex.

## Troubleshooting

- **FFmpeg not found**: Install it via your package manager
- **CUDA out of memory**: Use smaller models (`yolov8s.pt` instead of `yolov8m.pt`, Whisper `tiny` instead of `base`)
- **EasyOCR first run slow**: It downloads models on first use. Be patient.
