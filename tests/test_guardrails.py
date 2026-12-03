"""Guardrail tests: grounding, confidence, completeness, identifiers."""

from conftest import DOC_CLEAN, DOC_MISSING_DOB, DOC_WITH_SSN
from clinical_doc.guardrails import Guardrails


def test_clean_document_passes(extractor, guardrails):
    result = extractor.extract("doc-1", DOC_CLEAN)
    flags = guardrails.check(result.extracted, DOC_CLEAN)
    assert flags == []
    assert Guardrails.needs_review(flags) is False


def test_hallucinated_medication_is_flagged_high(hallucinating_extractor, guardrails):
    result = hallucinating_extractor.extract("doc-2", DOC_CLEAN)
    flags = guardrails.check(result.extracted, DOC_CLEAN)
    codes = {f.code for f in flags}
    assert "HALLUCINATION_RISK" in codes
    hallucination = [f for f in flags if f.code == "HALLUCINATION_RISK"][0]
    assert hallucination.severity == "high"
    assert hallucination.field == "medications"
    assert Guardrails.needs_review(flags) is True


def test_missing_required_field_is_flagged(extractor, guardrails):
    result = extractor.extract("doc-3", DOC_MISSING_DOB)
    flags = guardrails.check(result.extracted, DOC_MISSING_DOB)
    missing = [f for f in flags if f.code == "MISSING_REQUIRED_FIELD"]
    assert any(f.field == "date_of_birth" for f in missing)
    assert Guardrails.needs_review(flags) is True


def test_ssn_shaped_identifier_is_flagged(extractor, guardrails):
    result = extractor.extract("doc-4", DOC_WITH_SSN)
    flags = guardrails.check(result.extracted, DOC_WITH_SSN)
    assert any(f.code == "REAL_IDENTIFIER_RISK" for f in flags)
    assert Guardrails.needs_review(flags) is True


def test_low_confidence_field_is_flagged_medium(guardrails):
    from clinical_doc.models import ExtractedDocument

    extracted = ExtractedDocument(
        patient_name="Jane Synthetic",
        date_of_birth="1985-03-14",
        diagnoses=["Hypertension"],
        allergies=[],
        field_confidence={
            "patient_name": 0.95,
            "date_of_birth": 0.95,
            "diagnoses": 0.9,
            "allergies": 0.5,
        },
    )
    flags = guardrails.check(extracted, DOC_CLEAN)
    low = [f for f in flags if f.code == "LOW_CONFIDENCE"]
    assert len(low) == 1 and low[0].severity == "medium"
    # One medium flag alone does not trigger review.
    assert Guardrails.needs_review(flags) is False


def test_two_medium_flags_trigger_review(guardrails):
    from clinical_doc.models import GuardrailFlag

    flags = [
        GuardrailFlag(code="LOW_CONFIDENCE", severity="medium", message="a"),
        GuardrailFlag(code="LOW_CONFIDENCE", severity="medium", message="b"),
    ]
    assert Guardrails.needs_review(flags) is True
