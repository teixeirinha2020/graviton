"""Visual and text embeddings using CLIP."""

import numpy as np
from pathlib import Path


class Embedder:
    """CLIP embedding wrapper for vision-language retrieval."""

    def __init__(self, model_name: str = "ViT-B-32", pretrained: str = "openai", device: str = "auto"):
        import open_clip
        import torch

        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"

        self.device = device
        self.model, _, self.preprocess = open_clip.create_model_and_transforms(
            model_name, pretrained=pretrained
        )
        self.model = self.model.to(device).eval()
        self.tokenizer = open_clip.get_tokenizer(model_name)

    def embed_image(self, image: np.ndarray) -> np.ndarray:
        """
        Compute CLIP embedding for an image.

        Args:
            image: BGR image (OpenCV format).

        Returns:
            Normalized embedding vector (512-dim for ViT-B/32).
        """
        import torch
        from PIL import Image
        import cv2

        # Convert BGR to RGB PIL image
        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        pil_image = Image.fromarray(rgb)
        tensor = self.preprocess(pil_image).unsqueeze(0).to(self.device)

        with torch.no_grad():
            embedding = self.model.encode_image(tensor)
            embedding = embedding / embedding.norm(dim=-1, keepdim=True)

        return embedding.cpu().numpy().flatten()

    def embed_text(self, text: str) -> np.ndarray:
        """
        Compute CLIP embedding for a text query.

        Args:
            text: Query string.

        Returns:
            Normalized embedding vector.
        """
        import torch

        tokens = self.tokenizer([text]).to(self.device)

        with torch.no_grad():
            embedding = self.model.encode_text(tokens)
            embedding = embedding / embedding.norm(dim=-1, keepdim=True)

        return embedding.cpu().numpy().flatten()

    def similarity(self, image_emb: np.ndarray, text_emb: np.ndarray) -> float:
        """Compute cosine similarity between embeddings."""
        return float(np.dot(image_emb, text_emb))
