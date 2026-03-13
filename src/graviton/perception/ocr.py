"""OCR text extraction from images."""

from dataclasses import dataclass
import numpy as np


@dataclass
class TextRegion:
    """A detected text region in an image."""
    text: str
    confidence: float
    bbox: list[list[int]]  # Polygon points
    timestamp: float = 0.0


class OCREngine:
    """EasyOCR wrapper for text extraction."""

    def __init__(self, languages: list[str] = None, gpu: bool = True):
        import easyocr
        self.reader = easyocr.Reader(languages or ["en"], gpu=gpu)

    def extract(self, image: np.ndarray, timestamp: float = 0.0) -> list[TextRegion]:
        """
        Extract text from an image.

        Args:
            image: BGR image (OpenCV format).
            timestamp: Frame timestamp.

        Returns:
            List of TextRegion objects.
        """
        results = self.reader.readtext(image)
        regions = []

        for bbox, text, conf in results:
            if conf > 0.3:  # Filter low-confidence noise
                regions.append(TextRegion(
                    text=text,
                    confidence=float(conf),
                    bbox=bbox,
                    timestamp=timestamp,
                ))

        return regions
