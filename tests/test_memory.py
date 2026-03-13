"""Tests for the memory/event store module."""

import pytest
import tempfile
from pathlib import Path

from graviton.memory.store import EventStore, Event


@pytest.fixture
def store(tmp_path):
    """Create a temporary event store."""
    db_path = tmp_path / "test.db"
    s = EventStore(db_path)
    yield s
    s.close()


def test_add_and_retrieve_event(store):
    event = Event(
        timestamp=1.5,
        event_type="detection",
        label="laptop",
        confidence=0.92,
    )
    event_id = store.add_event(event)
    assert event_id is not None
    assert event_id > 0


def test_search_by_type(store):
    store.add_events_batch([
        Event(timestamp=1.0, event_type="detection", label="cup", confidence=0.8),
        Event(timestamp=2.0, event_type="text", label="EXIT", confidence=0.9),
        Event(timestamp=3.0, event_type="detection", label="laptop", confidence=0.7),
    ])

    detections = store.search(event_type="detection")
    assert len(detections) == 2

    texts = store.search(event_type="text")
    assert len(texts) == 1
    assert texts[0].label == "EXIT"


def test_search_by_label(store):
    store.add_events_batch([
        Event(timestamp=1.0, event_type="detection", label="cup", confidence=0.8),
        Event(timestamp=2.0, event_type="detection", label="coffee cup", confidence=0.6),
        Event(timestamp=3.0, event_type="detection", label="laptop", confidence=0.7),
    ])

    results = store.search(label="cup")
    assert len(results) == 2  # "cup" and "coffee cup"


def test_search_by_confidence(store):
    store.add_events_batch([
        Event(timestamp=1.0, event_type="detection", label="a", confidence=0.3),
        Event(timestamp=2.0, event_type="detection", label="b", confidence=0.6),
        Event(timestamp=3.0, event_type="detection", label="c", confidence=0.9),
    ])

    results = store.search(min_confidence=0.5)
    assert len(results) == 2


def test_search_by_time_range(store):
    store.add_events_batch([
        Event(timestamp=1.0, event_type="detection", label="a", confidence=0.8),
        Event(timestamp=5.0, event_type="detection", label="b", confidence=0.8),
        Event(timestamp=10.0, event_type="detection", label="c", confidence=0.8),
    ])

    results = store.search(time_start=3.0, time_end=7.0)
    assert len(results) == 1
    assert results[0].label == "b"


def test_summary(store):
    store.add_events_batch([
        Event(timestamp=1.0, event_type="detection", label="cup", confidence=0.8),
        Event(timestamp=2.0, event_type="text", label="EXIT", confidence=0.9),
    ])

    summary = store.get_summary()
    assert summary["total_events"] == 2
    assert summary["by_type"]["detection"] == 1
    assert summary["by_type"]["text"] == 1
