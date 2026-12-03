"""Pydantic models for the clinical document pipeline."""

from __future__ import annotations

from datetime import datetime
from enum import Enum
from typing import Literal

from pydantic import BaseModel, Field


class Medication(BaseModel):
    """One prescribed medication, as extracted from the document."""

    name: str
    dose: str = ""
    frequency: str = ""


class ExtractedDocument(BaseModel):
    """Structured clinical facts extracted from one document.

    Every field carries its own confidence so downstream guardrails can
    decide what needs a human to look at it.
    """

    patient_name: str = ""
    date_of_birth: str = ""
    diagnoses: list[str] = Field(default_factory=list)
    medications: list[Medication] = Field(default_factory=list)
    allergies: list[str] = Field(default_factory=list)
    follow_up: str = ""
    field_confidence: dict[str, float] = Field(default_factory=dict)


class GuardrailFlag(BaseModel):
    """One guardrail finding."""

    code: str
    severity: Literal["low", "medium", "high"]
    message: str
    field: str | None = None


class ExtractionResult(BaseModel):
    """The full outcome of processing one document."""

    document_id: str
    source_text: str
    extracted: ExtractedDocument
    flags: list[GuardrailFlag] = Field(default_factory=list)
    needs_review: bool = False
    created_at: datetime = Field(default_factory=datetime.utcnow)


class ReviewDecision(str, Enum):
    APPROVED = "approved"
    REJECTED = "rejected"


class ReviewItem(BaseModel):
    """A document waiting in (or resolved from) the human review queue."""

    document_id: str
    status: Literal["pending", "approved", "rejected"] = "pending"
    flags: list[GuardrailFlag] = Field(default_factory=list)
    reviewer: str | None = None
    note: str | None = None
    decided_at: datetime | None = None


class AuditEvent(BaseModel):
    """One append-only audit log entry."""

    ts: datetime = Field(default_factory=datetime.utcnow)
    event: str
    document_id: str | None = None
    actor: str = "system"
    details: dict = Field(default_factory=dict)


class DocumentIngestRequest(BaseModel):
    """JSON body for POST /v1/documents (plain-text ingestion)."""

    text: str = Field(min_length=1, max_length=200_000)
    source_name: str = "pasted-text"


class ReviewActionRequest(BaseModel):
    """Body for approve / reject on the review queue."""

    reviewer: str = Field(min_length=1)
    note: str = ""
