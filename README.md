# Clinical Document Intelligence

Ingest a clinical document, extract structured facts with an LLM,
check the extraction with guardrails, route anything doubtful to a
human reviewer, and log every step to an audit trail.

> **Portfolio demo.** All data in this repo is synthetic — invented
> patients, invented diagnoses, invented medications. It is not
> affiliated with any employer or health system, contains no real
> patient data, and is not a medical device. Do not use it with real
> clinical documents.

## Why

Clinical documents are long, unstructured, and high-stakes. An LLM can
draft the structured version, but an unchecked extraction is a patient
safety risk. This pipeline treats the model as an untrusted first
pass: every extracted value must be **grounded in the source text**,
every field carries a **confidence score**, and anything the guardrails
doubt goes to a **human review queue** before it is accepted. Every
ingest, routing decision and review is written to an append-only
**audit log**.

On the three synthetic fixtures in `data/`, the pipeline auto-accepts
the complete discharge summary and routes the incomplete one (missing
date of birth) to review — see
[Sample run](#sample-run).

## Architecture

```
  POST /v1/documents ──┐
  POST /v1/documents/  │
       upload (PDF)    ▼
                ┌─────────────────────┐
                │  Extractor          │  Bedrock-style client
                │  (Pydantic output)  │  Mock (offline) or boto3
                └────────┬────────────┘
                         ▼
                ┌─────────────────────┐
                │  Guardrails         │  grounding check, confidence,
                │                     │  completeness, identifier scan
                └────────┬────────────┘
                    pass │            │ fail
                         ▼             ▼
                ┌──────────────┐  ┌──────────────────┐
                │  Accepted    │  │  Review queue    │  approve /
                │  (stored)    │  │  (human-in-loop) │  reject
                └──────┬───────┘  └────────┬─────────┘
                       └─────────┬─────────┘
                                 ▼
                        ┌──────────────────┐
                        │  Audit log       │  JSONL, append-only
                        │  (data/audit.jsonl)
                        └──────────────────┘
```

### Guardrails

| Check | What it catches | Severity |
|---|---|---|
| Grounding | Extracted value not present in the source text (hallucination signal) | high |
| Confidence | Field confidence below threshold (`0.7`, configurable) | medium |
| Completeness | Required field missing (`patient_name`, `date_of_birth`, `diagnoses`) | high |
| Identifier scan | SSN- or MRN-shaped patterns in the document (demo data must be synthetic) | high |

A document needs review when it has **any high-severity flag, or two
or more medium-severity flags**.

### LLM client

The pipeline only depends on a small `BedrockClient` protocol
(`invoke(model_id, prompt) -> str`). Two implementations ship:

- **Mock** (default) — deterministic, rule-based extraction from the
  document text. Runs offline with no API key, so the whole system
  and CI work anywhere. Set `MOCK_HALLUCINATE=1` to make the mock
  inject a medication that is not in the source text, and watch the
  guardrail catch it.
- **Real** — wraps `boto3` `bedrock-runtime`. Set
  `BEDROCK_BACKEND=bedrock` with AWS credentials configured.

## Quick start

```bash
git clone <repo-url> && cd clinical-doc-intelligence
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
uvicorn clinical_doc.api:app --host 0.0.0.0 --port 8000
```

Or with Docker:

```bash
docker build -t clinical-doc .
docker run -p 8000:8000 clinical-doc
```

To use AWS Bedrock instead of the mock:

```bash
export BEDROCK_BACKEND=bedrock
export AWS_REGION=us-east-1
# AWS credentials via the usual boto3 chain (env vars, ~/.aws, IAM role)
uvicorn clinical_doc.api:app --port 8000
```

## Example requests

```bash
# Ingest plain text
curl -X POST localhost:8000/v1/documents \
  -H 'Content-Type: application/json' \
  -d '{"text": "Patient: Jane Synthetic\nDOB: 1985-03-14\nDiagnosis: Type 2 diabetes mellitus\nMedications:\n- Metformin 500mg twice daily\nAllergies: Penicillin\nFollow-up: Primary care visit in 4 weeks."}'
```

```json
{
  "document_id": "7c9e…",
  "extracted": {
    "patient_name": "Jane Synthetic",
    "date_of_birth": "1985-03-14",
    "diagnoses": ["Type 2 diabetes mellitus"],
    "medications": [{"name": "Metformin", "dose": "500mg", "frequency": "twice daily"}],
    "allergies": ["Penicillin"],
    "follow_up": "Primary care visit in 4 weeks.",
    "field_confidence": {"patient_name": 0.95, "date_of_birth": 0.95, "diagnoses": 0.9, "medications": 0.85, "allergies": 0.8, "follow_up": 0.9}
  },
  "flags": [],
  "needs_review": false
}
```

```bash
# Upload a PDF (see data/sample_discharge.pdf)
curl -X POST localhost:8000/v1/documents/upload \
  -F 'file=@data/sample_discharge.pdf'

# Human review queue
curl localhost:8000/v1/review?status=pending

# Approve / reject with a named reviewer (audited)
curl -X POST localhost:8000/v1/review/<document_id>/approve \
  -H 'Content-Type: application/json' \
  -d '{"reviewer": "dr.demo", "note": "DOB confirmed by phone."}'

# Audit trail
curl localhost:8000/v1/audit
curl "localhost:8000/v1/audit?document_id=<document_id>"
```

## Sample run

Using the three synthetic fixtures in `data/sample_documents.json`:

| Document | Outcome |
|---|---|
| `synthetic-discharge-001` (complete) | Auto-accepted, no flags |
| `synthetic-discharge-002` (no date of birth) | Routed to review — `MISSING_REQUIRED_FIELD` |
| `synthetic-note-003` (complete) | Auto-accepted, no flags |

These are demo outcomes on invented data, not production metrics.

## Configuration

Everything lives in `config/pipeline.yaml`:

- **bedrock_backend** — `mock` or `bedrock`
- **model_id** — model id passed to the client
- **confidence_threshold** — below this, a field is flagged
- **required_fields** — fields that must be present

## Tests

```bash
pip install -r requirements-dev.txt
PYTHONPATH=src pytest -q
```

Tests cover extraction, guardrail decisions (grounding, confidence,
completeness, identifier scan), the review queue lifecycle, the audit
log, and the FastAPI endpoints including PDF upload — all offline
against the mock client.

## Limitations

- The mock extractor is rule-based, not a real model — it demonstrates
  the pipeline shape, not extraction quality. Swap in the Bedrock
  client (or any client implementing the two-method protocol) for a
  real model.
- The review queue and document store are in-memory; restarting the
  service clears them. Only the audit log (`data/audit.jsonl`) is
  persisted. A real deployment wants a database and durable queues.
- PDF text extraction uses `pypdf`; scanned/image PDFs need OCR,
  which is out of scope here.
- The grounding check is token-based, not semantic — paraphrased
  values can be flagged even when they are correct. That is the safe
  direction for a demo: a false flag costs a human glance, a missed
  hallucination costs more.
