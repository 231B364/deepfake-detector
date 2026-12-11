# CPU image that serves the web app + API on port 8000.
# Build:  docker build -t deepfake-detector .
# Run:    docker run -p 8000:8000 -v "$(pwd)/models:/app/models" deepfake-detector
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
RUN apt-get update && apt-get install -y --no-install-recommends libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements.txt .
# CPU-only PyTorch keeps the image small (~1 GB instead of ~5 GB).
RUN pip install --no-cache-dir torch torchvision --index-url https://download.pytorch.org/whl/cpu \
    && pip install --no-cache-dir -r requirements.txt

COPY deepfake_detector ./deepfake_detector
COPY api ./api
COPY scripts ./scripts
RUN mkdir -p models

EXPOSE 8000
CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]
