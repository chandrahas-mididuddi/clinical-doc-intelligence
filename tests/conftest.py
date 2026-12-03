import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from clinical_doc.bedrock_client import MockBedrockClient  # noqa: E402
from clinical_doc.extractor import Extractor  # noqa: E402
from clinical_doc.guardrails import Guardrails  # noqa: E402

DOC_CLEAN = """Patient: Jane Synthetic
DOB: 1985-03-14
Diagnosis: Type 2 diabetes mellitus
Diagnosis: Hypertension
Medications:
- Metformin 500mg twice daily
- Lisinopril 10mg once daily
Allergies: Penicillin
Follow-up: Primary care visit in 4 weeks, repeat HbA1c in 3 months."""

DOC_MISSING_DOB = """Patient: Alex Demo
Diagnosis: Community-acquired pneumonia
Medications:
- Amoxicillin 500mg three times daily
Allergies: None known
Follow-up: Return if fever persists beyond 48 hours."""

DOC_WITH_SSN = DOC_CLEAN + "\nSSN: 123-45-6789\n"


@pytest.fixture()
def extractor():
    return Extractor(client=MockBedrockClient(), model_id="mock-extractor-v1")


@pytest.fixture()
def hallucinating_extractor():
    return Extractor(
        client=MockBedrockClient(inject_hallucination=True),
        model_id="mock-extractor-v1",
    )


@pytest.fixture()
def guardrails():
    return Guardrails()
