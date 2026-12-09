# PhaguSynth Backend Container (Self-Contained for Google Cloud Run from backend/)
# Deploy directly from backend/:
#   gcloud run deploy phagusynth-backend --source ./backend --region europe-west1 --allow-unauthenticated --memory 4Gi --cpu 2 --timeout 900 --no-cpu-throttling
FROM python:3.11-slim

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PORT=8080

RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 libglib2.0-0 libegl1 fonts-dejavu-core fonts-liberation \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir \
        fastapi>=0.115.0 \
        "uvicorn[standard]>=0.34.0" \
        pydantic>=2.10.0 \
        httpx>=0.28.0 \
        aiosqlite>=0.21.0 \
        numpy>=2.0.0 \
        pillow>=11.0.0 \
        reportlab>=4.2.0 \
        websockets>=14.0 \
        pytest>=8.0.0 && \
    pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu

# Preserve package layout /app/backend so `uvicorn backend.main:app` imports cleanly
COPY . /app/backend

RUN mkdir -p /app/outputs/batches /app/outputs/previews /app/outputs/arena

EXPOSE 8080

CMD ["sh", "-c", "exec python -m uvicorn backend.main:app --host 0.0.0.0 --port ${PORT:-8080} --workers 1 --ws auto --timeout-keep-alive 300"]
