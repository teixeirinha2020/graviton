"""Object detection using YOLOv8."""

from dataclasses import dataclass
import numpy as np


@dataclass
class Detection:
    """A single detected object."""
    label: str
    confidence: float
    bbox: tuple[int, int, int, int]  # x1, y1, x2, y2
    timestamp: float = 0.0


class Detector:
    """YOLOv8 object detector wrapper."""

    def __init__(self, model_name: str = "yolov8m.pt", confidence: float = 0.4, device: str = "auto"):
        from ultralytics import YOLO

        if device == "auto":
            import torch
            device = "cuda" if torch.cuda.is_available() else "cpu"

        self.model = YOLO(model_name)
        self.confidence = confidence
        self.device = device

    def detect(self, image: np.ndarray, timestamp: float = 0.0) -> list[Detection]:
        """
        Run object detection on a single frame.

        Args:
            image: BGR image (OpenCV format).
            timestamp: Frame timestamp for annotation.

        Returns:
            List of Detection objects.
        """
        results = self.model(image, conf=self.confidence, device=self.device, verbose=False)
        detections = []

        for result in results:
            for box in result.boxes:
                detections.append(Detection(
                    label=result.names[int(box.cls[0])],
                    confidence=float(box.conf[0]),
                    bbox=tuple(int(x) for x in box.xyxy[0].tolist()),
                    timestamp=timestamp,
                ))

        return detections
