"""
Privacy filters and data retention policies.

Applied at ingestion time to prevent storage of sensitive data
without proper consent.
"""

from datetime import datetime, timedelta
from pathlib import Path


class PrivacyFilter:
    """Applies privacy rules to perception outputs before storage."""

    def __init__(self, blur_unknown_faces: bool = True, max_retention_days: int = 7):
        self.blur_unknown_faces = blur_unknown_faces
        self.max_retention_days = max_retention_days

    def should_store_face(self, person_id: str | None, consent_registry) -> bool:
        """Check if a detected face should be stored or discarded."""
        if person_id is None:
            return False  # Unknown person — do not store face embedding
        return consent_registry.is_enrolled(person_id)

    def filter_pii_from_text(self, text: str) -> str:
        """
        Basic PII filter for OCR-detected text.
        Remove patterns that look like phone numbers, emails, etc.

        TODO: Replace with a proper NER-based PII detector.
        """
        import re
        # Mask email addresses
        text = re.sub(r'\b[\w.+-]+@[\w-]+\.[\w.]+\b', '[EMAIL]', text)
        # Mask phone numbers (basic pattern)
        text = re.sub(r'\b\d{3}[-.]?\d{3}[-.]?\d{4}\b', '[PHONE]', text)
        return text

    def enforce_retention(self, db_path: Path):
        """
        Delete events older than the retention period.

        TODO: Implement proper retention with configurable policies.
        """
        pass  # Placeholder for Phase 1+
