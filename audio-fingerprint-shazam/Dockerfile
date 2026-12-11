# ── Build stage ───────────────────────────────────────────────
FROM python:3.11-slim AS builder
ENV PIP_NO_CACHE_DIR=1 PYTHONDONTWRITEBYTECODE=1
WORKDIR /build
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential libsndfile1 ffmpeg \
 && rm -rf /var/lib/apt/lists/*
COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install --prefix=/install ".[demo]"

# ── Runtime stage ─────────────────────────────────────────────
FROM python:3.11-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
RUN apt-get update && apt-get install -y --no-install-recommends \
    libsndfile1 ffmpeg \
 && rm -rf /var/lib/apt/lists/
WORKDIR /app
COPY --from=builder /install /usr/local
COPY src ./src
COPY pyproject.toml README.md ./
COPY data ./data
EXPOSE 8000
CMD ["uvicorn", "afshazam.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
