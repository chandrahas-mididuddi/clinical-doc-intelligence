"""Guardrails: grounding, confidence, completeness and identifier checks.

Every extracted value must be traceable to the source text. Anything
that is not — a classic hallucination signal — is flagged high severity
and routes the document to a human reviewer.
"""

from __future__ import annotations

import re

from .models import ExtractedDocument, GuardrailFlag

# Looks like a real US Social Security Number. Synthetic demo data must
# never contain one; if it shows up, the document needs a human to look.
_SSN_RE = re.compile(r"\b\d{3}-\d{2}-\d{4}\b")
# Looks like a real medical record number (e.g. MRN: 12345678).
_MRN_RE = re.compile(r"\bMRN\s*[:#]?\s*\d{6,}\b", re.IGNORECASE)

# Fields the pipeline requires before a document can be auto-approved.
DEFAULT_REQUIRED_FIELDS = ("patient_name", "date_of_birth", "diagnoses")


def _normalise(value: str) -> str:
    return re.sub(r"\s+", " ", value.strip().lower())


def _is_grounded(value: str, source_text: str) -> bool:
    """True when the extracted value appears in the source document."""
    if not value:
        return True
    haystack = _normalise(source_text)
    # Multi-word values: every token must appear (order-insensitive, so
    # re-ordered phrases still count as grounded).
    tokens = [t for t in _normalise(value).split() if len(t) > 1]
    return all(token in haystack for token in tokens)


class Guardrails:
    """Configurable guardrail checks for one extraction result."""

    def __init__(
        self,
        confidence_threshold: float = 0.7,
        required_fields: tuple[str, ...] = DEFAULT_REQUIRED_FIELDS,
    ) -> None:
        self.confidence_threshold = confidence_threshold
        self.required_fields = required_fields

    def check(self, extracted: ExtractedDocument, source_text: str) -> list[GuardrailFlag]:
        flags: list[GuardrailFlag] = []

        # 1. Grounding — every value must come from the document.
        values: list[tuple[str, str]] = [
            ("patient_name", extracted.patient_name),
            ("date_of_birth", extracted.date_of_birth),
            ("follow_up", extracted.follow_up),
        ]
        values += [("diagnoses", d) for d in extracted.diagnoses]
        values += [("allergies", a) for a in extracted.allergies]
        for med in extracted.medications:
            values.append(("medications", med.name))
            if med.dose:
                values.append(("medications", med.dose))
        for field, value in values:
            if value and not _is_grounded(value, source_text):
                flags.append(
                    GuardrailFlag(
                        code="HALLUCINATION_RISK",
                        severity="high",
                        field=field,
                        message=f"Extracted value {value!r} does not appear in the source document.",
                    )
                )

        # 2. Confidence — fields below threshold need a human.
        for field, confidence in extracted.field_confidence.items():
            if confidence < self.confidence_threshold:
                flags.append(
                    GuardrailFlag(
                        code="LOW_CONFIDENCE",
                        severity="medium",
                        field=field,
                        message=f"Confidence {confidence:.2f} is below threshold {self.confidence_threshold:.2f}.",
                    )
                )

        # 3. Completeness — required fields must be present.
        present = {
            "patient_name": bool(extracted.patient_name),
            "date_of_birth": bool(extracted.date_of_birth),
            "diagnoses": bool(extracted.diagnoses),
            "medications": bool(extracted.medications),
            "allergies": bool(extracted.allergies),
            "follow_up": bool(extracted.follow_up),
        }
        for field in self.required_fields:
            if not present.get(field, False):
                flags.append(
                    GuardrailFlag(
                        code="MISSING_REQUIRED_FIELD",
                        severity="high",
                        field=field,
                        message=f"Required field {field!r} is missing from the extraction.",
                    )
                )

        # 4. Real identifiers — synthetic demo data must not contain them.
        if _SSN_RE.search(source_text) or _MRN_RE.search(source_text):
            flags.append(
                GuardrailFlag(
                    code="REAL_IDENTIFIER_RISK",
                    severity="high",
                    message="Document contains an SSN- or MRN-shaped identifier; "
                    "demo data must be synthetic only.",
                )
            )

        return flags

    @staticmethod
    def needs_review(flags: list[GuardrailFlag]) -> bool:
        """A document needs review if it has any high-severity flag, or
        two or more medium-severity flags."""
        high = sum(1 for f in flags if f.severity == "high")
        medium = sum(1 for f in flags if f.severity == "medium")
        return high >= 1 or medium >= 2
