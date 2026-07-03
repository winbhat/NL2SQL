# CPU-only image — no CUDA, matches the "Qwen on CPU" deployment goal.
FROM python:3.11-slim

WORKDIR /srv

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY app/ app/
COPY data/schema.sql data/schema.sql
COPY scripts/ scripts/

# Build-time placeholders — actual DB and FAISS index are generated at
# image build time so the container is ready to serve immediately.
RUN python scripts/generate_data.py --db data/retail_dw.sqlite --rows 50000
RUN python scripts/build_schema_index.py

WORKDIR /srv/app
EXPOSE 8000
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]
