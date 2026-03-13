"""
Consent management for person enrollment.

Privacy-first design: no biometric data is stored without explicit consent.
This module manages the consent registry and enrollment workflow.
"""

import json
from pathlib import Path
from datetime import datetime


class ConsentRegistry:
    """Manages consent for person identification and data storage."""

    def __init__(self, registry_path: str | Path = "./data/processed/consent.json"):
        self.registry_path = Path(registry_path)
        self.registry_path.parent.mkdir(parents=True, exist_ok=True)
        self._load()

    def _load(self):
        if self.registry_path.exists():
            self.registry = json.loads(self.registry_path.read_text())
        else:
            self.registry = {"persons": {}, "version": 1}

    def _save(self):
        self.registry_path.write_text(json.dumps(self.registry, indent=2))

    def enroll(self, person_id: str, name: str, consent_given: bool = True) -> bool:
        """
        Enroll a person with explicit consent.

        Args:
            person_id: Unique identifier.
            name: Display name.
            consent_given: Must be True to proceed.

        Returns:
            True if enrollment succeeded.
        """
        if not consent_given:
            return False

        self.registry["persons"][person_id] = {
            "name": name,
            "enrolled_at": datetime.now().isoformat(),
            "consent": True,
            "active": True,
        }
        self._save()
        return True

    def revoke(self, person_id: str):
        """Revoke consent and delete stored data for a person."""
        if person_id in self.registry["persons"]:
            self.registry["persons"][person_id]["active"] = False
            self.registry["persons"][person_id]["revoked_at"] = datetime.now().isoformat()
            self._save()
            # TODO: Also delete embeddings and events referencing this person

    def is_enrolled(self, person_id: str) -> bool:
        """Check if a person is actively enrolled with consent."""
        person = self.registry["persons"].get(person_id, {})
        return person.get("active", False) and person.get("consent", False)

    def list_enrolled(self) -> list[dict]:
        """List all actively enrolled persons."""
        return [
            {"id": pid, **data}
            for pid, data in self.registry["persons"].items()
            if data.get("active", False)
        ]
