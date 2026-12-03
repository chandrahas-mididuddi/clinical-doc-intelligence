"""Human-in-the-loop review queue (in-memory)."""

from __future__ import annotations

from datetime import datetime

from .models import GuardrailFlag, ReviewItem


class ReviewQueue:
    """Pending / decided review items, keyed by document id."""

    def __init__(self) -> None:
        self._items: dict[str, ReviewItem] = {}

    def enqueue(self, document_id: str, flags: list[GuardrailFlag]) -> ReviewItem:
        item = ReviewItem(document_id=document_id, flags=flags)
        self._items[document_id] = item
        return item

    def get(self, document_id: str) -> ReviewItem | None:
        return self._items.get(document_id)

    def list(self, status: str | None = None) -> list[ReviewItem]:
        items = list(self._items.values())
        if status is not None:
            items = [i for i in items if i.status == status]
        return items

    def decide(
        self, document_id: str, decision: str, reviewer: str, note: str = ""
    ) -> ReviewItem:
        item = self._items.get(document_id)
        if item is None:
            raise KeyError(f"No review item for document {document_id!r}")
        if item.status != "pending":
            raise ValueError(f"Review item {document_id!r} is already {item.status}")
        if decision not in {"approved", "rejected"}:
            raise ValueError(f"Unknown decision {decision!r}")
        item.status = decision  # type: ignore[assignment]
        item.reviewer = reviewer
        item.note = note
        item.decided_at = datetime.utcnow()
        return item
