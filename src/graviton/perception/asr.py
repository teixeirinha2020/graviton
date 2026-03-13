"""Speech-to-text using OpenAI Whisper."""

from dataclasses import dataclass
from pathlib import Path


@dataclass
class Segment:
    """A transcribed speech segment."""
    text: str
    start: float   # Start time in seconds
    end: float     # End time in seconds
    language: str | None = None


class ASREngine:
    """OpenAI Whisper wrapper for speech transcription."""

    def __init__(self, model_name: str = "base", device: str = "auto"):
        import whisper
        import torch

        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"

        self.model = whisper.load_model(model_name, device=device)

    def transcribe(self, audio_path: str | Path) -> list[Segment]:
        """
        Transcribe an audio file.

        Args:
            audio_path: Path to WAV or MP3 file.

        Returns:
            List of timestamped Segment objects.
        """
        result = self.model.transcribe(str(audio_path), word_timestamps=False)
        segments = []

        for seg in result.get("segments", []):
            segments.append(Segment(
                text=seg["text"].strip(),
                start=seg["start"],
                end=seg["end"],
                language=result.get("language"),
            ))

        return segments
