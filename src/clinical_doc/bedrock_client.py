"""Bedrock-style LLM client with an offline mock fallback.

The pipeline only ever talks to the :class:`BedrockClient` protocol.
:class:`MockBedrockClient` extracts structured facts deterministically
from the document text with regexes, so the whole system — and CI —
runs with no API key and no network. :class:`RealBedrockClient` wraps
``boto3`` ``bedrock-runtime`` for deployments that have AWS credentials;
it is only constructed when ``BEDROCK_BACKEND=bedrock``.
"""

from __future__ import annotations

import json
import re
from typing import Any, Protocol

# Matches a labelled line such as "Diagnosis: Type 2 diabetes" or a
# bare header such as "Medications:" (empty value allowed).
_LABEL_RE = re.compile(r"^([A-Za-z /\-]+):\s*(.*)$", re.MULTILINE)
# Matches list items such as "- Metformin 500mg twice daily".
_ITEM_RE = re.compile(r"^[-*•]\s*(.+)$", re.MULTILINE)


def _labelled_value(text: str, *labels: str) -> str | None:
    for match in _LABEL_RE.finditer(text):
        if match.group(1).strip().lower() in {label.lower() for label in labels}:
            value = match.group(2).strip()
            if value:
                return value
    return None


def _labelled_items(text: str, *labels: str) -> list[str]:
    """Values under a labelled header, e.g. 'Medications:' then '- ...' lines."""
    lines = text.splitlines()
    items: list[str] = []
    capturing = False
    for line in lines:
        stripped = line.strip()
        label_match = _LABEL_RE.match(stripped)
        if label_match and label_match.group(1).strip().lower() in {
            label.lower() for label in labels
        }:
            value = label_match.group(2).strip()
            if value and value.lower() not in {"none", "none known", "n/a"}:
                items.append(value)
            capturing = True
            continue
        if capturing:
            item_match = _ITEM_RE.match(stripped)
            if item_match:
                items.append(item_match.group(1).strip())
                continue
            if stripped == "" or _LABEL_RE.match(stripped):
                capturing = False
    return items


def _parse_medication(raw: str) -> dict[str, str]:
    """Split 'Metformin 500mg twice daily' into name / dose / frequency."""
    parts = raw.split()
    name = parts[0] if parts else raw
    rest = " ".join(parts[1:])
    dose_match = re.search(r"\d+\s*(?:mg|mcg|g|ml|units|%)", rest, re.IGNORECASE)
    dose = dose_match.group(0) if dose_match else ""
    frequency = rest.replace(dose, "").strip(" ,") if dose else rest
    return {"name": name, "dose": dose, "frequency": frequency}


def mock_extract(text: str, inject_hallucination: bool = False) -> dict[str, Any]:
    """Deterministic rule-based extraction, standing in for an LLM call.

    Returns a JSON-shaped dict with a ``field_confidence`` map. When
    ``inject_hallucination`` is set, a medication that does not appear in
    the source text is added — the guardrails are expected to catch it.
    """
    name = _labelled_value(text, "Patient", "Patient Name", "Name") or ""
    dob = _labelled_value(text, "DOB", "Date of Birth") or ""
    diagnoses = _labelled_items(text, "Diagnosis", "Diagnoses", "Assessment")
    if not diagnoses:
        single = _labelled_value(text, "Diagnosis", "Diagnoses", "Assessment")
        diagnoses = [single] if single else []
    meds_raw = _labelled_items(text, "Medications", "Medication", "Current Medications")
    allergies_raw = _labelled_items(text, "Allergies", "Allergy")
    if not allergies_raw:
        single = _labelled_value(text, "Allergies", "Allergy")
        allergies_raw = [single] if single and single.lower() not in {"none", "none known", "n/a"} else []
    follow_up = _labelled_value(text, "Follow-up", "Follow Up", "Plan") or ""

    medications = [_parse_medication(m) for m in meds_raw]
    if inject_hallucination:
        medications.append({"name": "Warfarin", "dose": "5mg", "frequency": "daily"})

    confidence: dict[str, float] = {
        "patient_name": 0.95 if name else 0.0,
        "date_of_birth": 0.95 if dob else 0.0,
        "diagnoses": 0.9 if diagnoses else 0.0,
        "medications": 0.85 if medications else 0.0,
        "allergies": 0.8 if allergies_raw else 0.5,
        "follow_up": 0.9 if follow_up else 0.0,
    }
    return {
        "patient_name": name,
        "date_of_birth": dob,
        "diagnoses": diagnoses,
        "medications": medications,
        "allergies": allergies_raw,
        "follow_up": follow_up,
        "field_confidence": confidence,
    }


class BedrockClient(Protocol):
    """Minimal Bedrock-style interface the pipeline depends on."""

    def invoke(self, model_id: str, prompt: str) -> str:
        """Send a prompt, return the model's raw text response."""
        ...


class MockBedrockClient:
    """Offline stand-in for a Bedrock model invocation.

    The prompt is expected to contain the document after a
    ``<document>`` marker; extraction is rule-based and deterministic.
    """

    def __init__(self, inject_hallucination: bool = False) -> None:
        self.inject_hallucination = inject_hallucination

    def invoke(self, model_id: str, prompt: str) -> str:
        marker = "<document>"
        text = prompt.split(marker, 1)[1] if marker in prompt else prompt
        result = mock_extract(text, inject_hallucination=self.inject_hallucination)
        return json.dumps(result)


class RealBedrockClient:
    """Thin wrapper around boto3 ``bedrock-runtime``.

    Only used when the deployment has AWS credentials. ``boto3`` is an
    optional dependency — importing it happens here, lazily, so the
    mock path never needs it.
    """

    def __init__(self, region: str = "us-east-1") -> None:
        try:
            import boto3  # type: ignore[import-not-found]
        except ImportError as exc:  # pragma: no cover - needs AWS env
            raise RuntimeError(
                "boto3 is required for BEDROCK_BACKEND=bedrock; "
                "install it with `pip install boto3` or use the mock backend."
            ) from exc
        self._client = boto3.client("bedrock-runtime", region_name=region)

    def invoke(self, model_id: str, prompt: str) -> str:
        body = json.dumps(
            {
                "anthropic_version": "bedrock-2023-05-31",
                "max_tokens": 2048,
                "messages": [{"role": "user", "content": prompt}],
            }
        )
        response = self._client.invoke_model(modelId=model_id, body=body)
        payload = json.loads(response["body"].read())
        return payload["content"][0]["text"]
