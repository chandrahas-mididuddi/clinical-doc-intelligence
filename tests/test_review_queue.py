"""Review queue and audit log tests."""

import pytest

from clinical_doc.audit import AuditLog
from clinical_doc.models import AuditEvent, GuardrailFlag
from clinical_doc.review_queue import ReviewQueue


def test_enqueue_and_decide():
    queue = ReviewQueue()
    flags = [GuardrailFlag(code="HALLUCINATION_RISK", severity="high", message="x")]
    item = queue.enqueue("doc-1", flags)
    assert item.status == "pending"
    assert queue.list(status="pending") == [item]

    decided = queue.decide("doc-1", "approved", reviewer="dr.demo", note="verified")
    assert decided.status == "approved"
    assert decided.reviewer == "dr.demo"
    assert decided.decided_at is not None
    assert queue.list(status="pending") == []


def test_decide_unknown_document_raises():
    with pytest.raises(KeyError):
        ReviewQueue().decide("nope", "approved", reviewer="x")


def test_decide_twice_raises():
    queue = ReviewQueue()
    queue.enqueue("doc-1", [])
    queue.decide("doc-1", "rejected", reviewer="x")
    with pytest.raises(ValueError, match="already rejected"):
        queue.decide("doc-1", "approved", reviewer="y")


def test_audit_log_roundtrip(tmp_path):
    log = AuditLog(tmp_path / "audit.jsonl")
    log.append(AuditEvent(event="document_ingested", document_id="doc-1"))
    log.append(AuditEvent(event="review_approved", document_id="doc-1", actor="dr.demo"))
    events = log.read_all()
    assert [e.event for e in events] == ["document_ingested", "review_approved"]
    assert log.read_for_document("doc-1")[1].actor == "dr.demo"
    assert log.read_for_document("other") == []


def test_audit_log_missing_file_reads_empty(tmp_path):
    assert AuditLog(tmp_path / "nope.jsonl").read_all() == []
