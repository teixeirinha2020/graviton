"""Event store: SQLite-backed structured storage for detected events."""

import sqlite3
import json
from pathlib import Path
from dataclasses import dataclass, asdict
from typing import Optional


@dataclass
class Event:
    """A single stored event from perception."""
    id: int | None = None
    timestamp: float = 0.0
    event_type: str = ""        # "detection", "text", "speech", "scene"
    label: str = ""             # Object class, text content, etc.
    confidence: float = 0.0
    bbox: str = ""              # JSON-encoded bounding box
    metadata: str = ""          # JSON-encoded extra data
    source_video: str = ""
    frame_path: str = ""


class EventStore:
    """SQLite-backed event storage."""

    def __init__(self, db_path: str | Path = "./data/processed/graviton.db"):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(str(self.db_path))
        self.conn.row_factory = sqlite3.Row
        self._create_tables()

    def _create_tables(self):
        self.conn.execute("""
            CREATE TABLE IF NOT EXISTS events (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp REAL NOT NULL,
                event_type TEXT NOT NULL,
                label TEXT NOT NULL,
                confidence REAL DEFAULT 0.0,
                bbox TEXT DEFAULT '',
                metadata TEXT DEFAULT '{}',
                source_video TEXT DEFAULT '',
                frame_path TEXT DEFAULT '',
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        """)
        self.conn.execute("""
            CREATE INDEX IF NOT EXISTS idx_events_timestamp ON events(timestamp)
        """)
        self.conn.execute("""
            CREATE INDEX IF NOT EXISTS idx_events_type ON events(event_type)
        """)
        self.conn.execute("""
            CREATE INDEX IF NOT EXISTS idx_events_label ON events(label)
        """)
        self.conn.commit()

    def add_event(self, event: Event) -> int:
        """Insert an event and return its ID."""
        cursor = self.conn.execute(
            """INSERT INTO events (timestamp, event_type, label, confidence, bbox, metadata, source_video, frame_path)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
            (event.timestamp, event.event_type, event.label, event.confidence,
             event.bbox, event.metadata, event.source_video, event.frame_path),
        )
        self.conn.commit()
        return cursor.lastrowid

    def add_events_batch(self, events: list[Event]):
        """Insert multiple events efficiently."""
        self.conn.executemany(
            """INSERT INTO events (timestamp, event_type, label, confidence, bbox, metadata, source_video, frame_path)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
            [(e.timestamp, e.event_type, e.label, e.confidence,
              e.bbox, e.metadata, e.source_video, e.frame_path) for e in events],
        )
        self.conn.commit()

    def search(
        self,
        event_type: Optional[str] = None,
        label: Optional[str] = None,
        min_confidence: float = 0.0,
        time_start: Optional[float] = None,
        time_end: Optional[float] = None,
        limit: int = 50,
    ) -> list[Event]:
        """Search events with filters."""
        query = "SELECT * FROM events WHERE confidence >= ?"
        params: list = [min_confidence]

        if event_type:
            query += " AND event_type = ?"
            params.append(event_type)
        if label:
            query += " AND label LIKE ?"
            params.append(f"%{label}%")
        if time_start is not None:
            query += " AND timestamp >= ?"
            params.append(time_start)
        if time_end is not None:
            query += " AND timestamp <= ?"
            params.append(time_end)

        query += " ORDER BY timestamp DESC LIMIT ?"
        params.append(limit)

        rows = self.conn.execute(query, params).fetchall()
        return [Event(**{k: v for k, v in dict(row).items() if k != "created_at"}) for row in rows]

    def get_summary(self) -> dict:
        """Get a summary of stored events."""
        row = self.conn.execute("SELECT COUNT(*) as total FROM events").fetchone()
        types = self.conn.execute(
            "SELECT event_type, COUNT(*) as cnt FROM events GROUP BY event_type"
        ).fetchall()
        return {
            "total_events": row["total"],
            "by_type": {r["event_type"]: r["cnt"] for r in types},
        }

    def close(self):
        self.conn.close()
