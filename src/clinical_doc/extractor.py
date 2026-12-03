"""Document extraction: prompt the LLM client, validate the result."""

from __future__ import annotations

import json
import uuid

from .bedrock_client import BedrockClient
from .models import ExtractedDocument, ExtractionResult, GuardrailFlag

EXTRACTION_PROMPT = """Extract structured clinical facts from the document below.
Return ONLY a JSON object with these keys: patient_name, date_of_birth,
diagnoses (list of strings), medications (list of {name, dose, frequency}),
allergies (list of strings), follow_up, field_confidence (object mapping
each field name to a 0-1 confidence). Do not invent values that are not in
the document. If a field is absent, use an empty string or empty list.

<document>
{document}
"""


class Extractor:
    """Runs a document through the LLM client and validates the output."""

    def __init__(self, client: BedrockClient, model_id: str) -> None:
        self.client = client
        self.model_id = model_id

    def extract(self, document_id: str, text: str) -> ExtractionResult:
        # NOTE: str.replace, not .format — the prompt contains literal
        # braces ("{name, dose, frequency}") that .format would try to fill.
        prompt = EXTRACTION_PROMPT.replace("{document}", text)
        raw = self.client.invoke(self.model_id, prompt)
        try:
            payload = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise ValueError(f"LLM returned non-JSON output: {raw[:200]!r}") from exc
        extracted = ExtractedDocument.model_validate(payload)
        return ExtractionResult(
            document_id=document_id or str(uuid.uuid4()),
            source_text=text,
            extracted=extracted,
        )
