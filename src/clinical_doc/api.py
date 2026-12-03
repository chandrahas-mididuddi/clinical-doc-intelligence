"""FastAPI service: ingest -> extract -> guardrails -> review -> audit."""

from __future__ import annotations

import os
import uuid
from pathlib import Path

import yaml
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import JSONResponse

from .audit import AuditLog
from .bedrock_client import MockBedrockClient, RealBedrockClient
from .extractor import Extractor
from .guardrails import Guardrails
from .models import (
    AuditEvent,
    DocumentIngestRequest,
    ExtractionResult,
    ReviewActionRequest,
)

BASE_DIR = Path(__file__).resolve().parents[2]


def load_config(path: str | Path | None = None) -> dict:
    config_path = Path(path) if path else BASE_DIR / "config" / "pipeline.yaml"
    if not config_path.exists():
        return {}
    with open(config_path, encoding="utf-8") as fh:
        return yaml.safe_load(fh) or {}


def _extract_pdf_text(data: bytes) -> str:
    try:
        from pypdf import PdfReader  # type: ignore[import-not-found]
    except ImportError as exc:
        raise HTTPException(
            status_code=501,
            detail="PDF ingestion needs pypdf; install it with `pip install pypdf`.",
        ) from exc
    import io

    reader = PdfReader(io.BytesIO(data))
    pages = [(page.extract_text() or "") for page in reader.pages]
    return "\n".join(pages).strip()


def create_app(
    config_path: str | Path | None = None, audit_path: str | Path | None = None
) -> FastAPI:
    config = load_config(config_path)
    backend = os.environ.get("BEDROCK_BACKEND", config.get("bedrock_backend", "mock"))
    model_id = os.environ.get("MODEL_ID", config.get("model_id", "mock-extractor-v1"))
    if backend == "bedrock":
        client: MockBedrockClient | RealBedrockClient = RealBedrockClient(
            region=os.environ.get("AWS_REGION", "us-east-1")
        )
    else:
        client = MockBedrockClient(
            inject_hallucination=os.environ.get("MOCK_HALLUCINATE", "0") == "1"
        )

    extractor = Extractor(client=client, model_id=model_id)
    guardrails = Guardrails(
        confidence_threshold=float(config.get("confidence_threshold", 0.7)),
        required_fields=tuple(config.get("required_fields", ["patient_name", "date_of_birth", "diagnoses"])),
    )
    audit = AuditLog(audit_path or BASE_DIR / "data" / "audit.jsonl")

    from .review_queue import ReviewQueue

    queue = ReviewQueue()
    documents: dict[str, ExtractionResult] = {}

    app = FastAPI(title="clinical-doc-intelligence", version="0.1.0")

    def _process(document_id: str, text: str, source_name: str) -> ExtractionResult:
        if not text.strip():
            raise HTTPException(status_code=400, detail="Document text is empty.")
        result = extractor.extract(document_id, text)
        result.flags = guardrails.check(result.extracted, text)
        result.needs_review = Guardrails.needs_review(result.flags)
        documents[result.document_id] = result
        audit.append(
            AuditEvent(
                event="document_ingested",
                document_id=result.document_id,
                details={"source_name": source_name, "needs_review": result.needs_review,
                         "flag_count": len(result.flags)},
            )
        )
        if result.needs_review:
            queue.enqueue(result.document_id, result.flags)
            audit.append(
                AuditEvent(
                    event="routed_to_review",
                    document_id=result.document_id,
                    details={"flags": [f.code for f in result.flags]},
                )
            )
        return result

    @app.get("/health")
    def health() -> dict:
        return {"status": "ok", "backend": backend, "model_id": model_id}

    @app.post("/v1/documents", response_model=ExtractionResult)
    def ingest_json(payload: DocumentIngestRequest) -> ExtractionResult:
        return _process(str(uuid.uuid4()), payload.text, payload.source_name)

    @app.post("/v1/documents/upload", response_model=ExtractionResult)
    async def ingest_upload(file: UploadFile = File(...)) -> ExtractionResult:
        data = await file.read()
        if file.content_type == "application/pdf" or (file.filename or "").lower().endswith(".pdf"):
            text = _extract_pdf_text(data)
        else:
            text = data.decode("utf-8", errors="replace")
        return _process(str(uuid.uuid4()), text, file.filename or "upload")

    @app.get("/v1/documents/{document_id}", response_model=ExtractionResult)
    def get_document(document_id: str) -> ExtractionResult:
        result = documents.get(document_id)
        if result is None:
            raise HTTPException(status_code=404, detail="Document not found.")
        return result

    @app.get("/v1/review")
    def list_review(status: str | None = None) -> dict:
        return {"items": [i.model_dump() for i in queue.list(status)]}

    @app.post("/v1/review/{document_id}/approve")
    def approve_review(document_id: str, payload: ReviewActionRequest) -> dict:
        try:
            item = queue.decide(document_id, "approved", payload.reviewer, payload.note)
        except KeyError:
            raise HTTPException(status_code=404, detail="Review item not found.")
        except ValueError as exc:
            raise HTTPException(status_code=409, detail=str(exc))
        audit.append(
            AuditEvent(event="review_approved", document_id=document_id,
                       actor=payload.reviewer, details={"note": payload.note})
        )
        return {"document_id": document_id, "status": item.status}

    @app.post("/v1/review/{document_id}/reject")
    def reject_review(document_id: str, payload: ReviewActionRequest) -> dict:
        try:
            item = queue.decide(document_id, "rejected", payload.reviewer, payload.note)
        except KeyError:
            raise HTTPException(status_code=404, detail="Review item not found.")
        except ValueError as exc:
            raise HTTPException(status_code=409, detail=str(exc))
        audit.append(
            AuditEvent(event="review_rejected", document_id=document_id,
                       actor=payload.reviewer, details={"note": payload.note})
        )
        return {"document_id": document_id, "status": item.status}

    @app.get("/v1/audit")
    def list_audit(document_id: str | None = None) -> dict:
        events = audit.read_for_document(document_id) if document_id else audit.read_all()
        return {"events": [e.model_dump(mode="json") for e in events]}

    return app


app = create_app()
