"""Extractor tests: structured output from synthetic documents."""

from clinical_doc.bedrock_client import mock_extract


def test_clean_document_extracts_all_fields(extractor):
    result = extractor.extract("doc-1", "Patient: Jane Synthetic\nDOB: 1985-03-14\n"
                               "Diagnosis: Type 2 diabetes mellitus\n"
                               "Medications:\n- Metformin 500mg twice daily\n"
                               "Allergies: Penicillin\n"
                               "Follow-up: Primary care visit in 4 weeks.")
    ext = result.extracted
    assert ext.patient_name == "Jane Synthetic"
    assert ext.date_of_birth == "1985-03-14"
    assert ext.diagnoses == ["Type 2 diabetes mellitus"]
    assert ext.medications[0].name == "Metformin"
    assert ext.medications[0].dose == "500mg"
    assert ext.allergies == ["Penicillin"]
    assert ext.follow_up == "Primary care visit in 4 weeks."
    assert ext.field_confidence["patient_name"] == 0.95


def test_missing_fields_get_empty_values(extractor):
    result = extractor.extract("doc-2", "Patient: Alex Demo\nDiagnosis: Migraine\n")
    assert result.extracted.date_of_birth == ""
    assert result.extracted.field_confidence["date_of_birth"] == 0.0


def test_mock_client_returns_valid_json():
    import json

    from clinical_doc.bedrock_client import MockBedrockClient

    raw = MockBedrockClient().invoke("mock-extractor-v1", "<document>\nPatient: X\n")
    payload = json.loads(raw)
    assert "field_confidence" in payload
    assert payload["patient_name"] == "X"


def test_hallucination_injection_adds_unseen_medication(hallucinating_extractor):
    result = hallucinating_extractor.extract("doc-3", "Patient: Jane Synthetic\n"
                                            "DOB: 1985-03-14\n"
                                            "Diagnosis: Hypertension\n")
    names = [m.name for m in result.extracted.medications]
    assert "Warfarin" in names


def test_extractor_rejects_non_json_output():
    class BadClient:
        def invoke(self, model_id, prompt):
            return "not json at all"

    from clinical_doc.extractor import Extractor

    with __import__("pytest").raises(ValueError, match="non-JSON"):
        Extractor(client=BadClient(), model_id="bad").extract("doc-4", "text")


def test_mock_extract_medication_parsing():
    parsed = mock_extract("Medications:\n- Sumatriptan 50mg as needed\n")
    assert parsed["medications"][0] == {
        "name": "Sumatriptan", "dose": "50mg", "frequency": "as needed",
    }
