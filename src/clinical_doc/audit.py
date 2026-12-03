"""Append-only audit log (JSONL)."""

from __future__ import annotations

import json
from pathlib import Path

from .models import AuditEvent


class AuditLog:
    """Writes one JSON object per line; never overwrites history."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def append(self, event: AuditEvent) -> None:
        line = event.model_dump_json()
        with open(self.path, "a", encoding="utf-8") as fh:
            fh.write(line + "\n")

    def read_all(self) -> list[AuditEvent]:
        if not self.path.exists():
            return []
        events: list[AuditEvent] = []
        with open(self.path, encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if line:
                    events.append(AuditEvent.model_validate_json(line))
        return events

    def read_for_document(self, document_id: str) -> list[AuditEvent]:
        return [e for e in self.read_all() if e.document_id == document_id]
