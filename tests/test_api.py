"""API tests: ingest (text + PDF), review flow, audit."""

import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from clinical_doc.api import create_app
from conftest import DOC_CLEAN, DOC_MISSING_DOB


@pytest.fixture()
def client(tmp_path):
    app = create_app(audit_path=tmp_path / "audit.jsonl")
    return TestClient(app)


def test_health(client):
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"
    assert response.json()["backend"] == "mock"


def test_ingest_clean_document_needs_no_review(client):
    response = client.post("/v1/documents", json={"text": DOC_CLEAN})
    assert response.status_code == 200
    body = response.json()
    assert body["extracted"]["patient_name"] == "Jane Synthetic"
    assert body["needs_review"] is False
    assert body["flags"] == []

    fetched = client.get(f"/v1/documents/{body['document_id']}")
    assert fetched.status_code == 200
    assert fetched.json()["document_id"] == body["document_id"]


def test_ingest_incomplete_document_goes_to_review(client):
    response = client.post("/v1/documents", json={"text": DOC_MISSING_DOB})
    assert response.status_code == 200
    body = response.json()
    assert body["needs_review"] is True
    assert any(f["code"] == "MISSING_REQUIRED_FIELD" for f in body["flags"])

    queue = client.get("/v1/review", params={"status": "pending"})
    assert queue.status_code == 200
    assert len(queue.json()["items"]) == 1
    assert queue.json()["items"][0]["document_id"] == body["document_id"]


def test_review_approve_flow_and_audit(client):
    created = client.post("/v1/documents", json={"text": DOC_MISSING_DOB}).json()
    doc_id = created["document_id"]

    approved = client.post(
        f"/v1/review/{doc_id}/approve",
        json={"reviewer": "dr.demo", "note": "DOB confirmed by phone."},
    )
    assert approved.status_code == 200
    assert approved.json()["status"] == "approved"

    # Approving twice is a conflict.
    again = client.post(
        f"/v1/review/{doc_id}/approve", json={"reviewer": "dr.demo"}
    )
    assert again.status_code == 409

    audit = client.get("/v1/audit", params={"document_id": doc_id}).json()["events"]
    kinds = [e["event"] for e in audit]
    assert kinds == ["document_ingested", "routed_to_review", "review_approved"]


def test_review_reject_flow(client):
    created = client.post("/v1/documents", json={"text": DOC_MISSING_DOB}).json()
    doc_id = created["document_id"]
    rejected = client.post(
        f"/v1/review/{doc_id}/reject",
        json={"reviewer": "dr.demo", "note": "Illegible scan."},
    )
    assert rejected.status_code == 200
    assert rejected.json()["status"] == "rejected"


def test_review_unknown_document_404s(client):
    response = client.post(
        "/v1/review/does-not-exist/approve", json={"reviewer": "dr.demo"}
    )
    assert response.status_code == 404


def test_get_unknown_document_404s(client):
    assert client.get("/v1/documents/does-not-exist").status_code == 404


def test_ingest_empty_text_400s(client):
    assert client.post("/v1/documents", json={"text": "   "}).status_code == 400


def test_upload_pdf_fixture(client):
    pdf_path = Path(__file__).resolve().parents[1] / "data" / "sample_discharge.pdf"
    with open(pdf_path, "rb") as fh:
        response = client.post(
            "/v1/documents/upload",
            files={"file": ("sample_discharge.pdf", fh, "application/pdf")},
        )
    assert response.status_code == 200
    body = response.json()
    assert body["extracted"]["patient_name"] == "Jane Synthetic"
    assert body["extracted"]["diagnoses"] == ["Type 2 diabetes mellitus", "Hypertension"]


def test_upload_plain_text_file(client):
    response = client.post(
        "/v1/documents/upload",
        files={"file": ("note.txt", DOC_CLEAN.encode(), "text/plain")},
    )
    assert response.status_code == 200
    assert response.json()["extracted"]["patient_name"] == "Jane Synthetic"


def test_sample_documents_fixture_loads():
    fixture_path = Path(__file__).resolve().parents[1] / "data" / "sample_documents.json"
    docs = json.loads(fixture_path.read_text())
    assert len(docs) == 3
    assert all("synthetic" in d["source_name"] for d in docs)
