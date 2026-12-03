FROM python:3.11-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY config/ ./config/
COPY data/ ./data/
COPY src/ ./src/

ENV PYTHONPATH=/app/src
ENV BEDROCK_BACKEND=mock

EXPOSE 8000

CMD ["uvicorn", "clinical_doc.api:app", "--host", "0.0.0.0", "--port", "8000"]
