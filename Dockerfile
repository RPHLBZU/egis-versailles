# syntax=docker/dockerfile:1.7
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_PROGRESS_BAR=on

WORKDIR /app

# System deps (minimal; extend if native wheels fail on your platform)
RUN apt-get update && apt-get install -y --no-install-recommends \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Copy project
COPY . /app

# Install python deps and package (with persistent pip cache for restarts)
# BuildKit cache mount keeps downloaded wheels (e.g., torch, faiss) across rebuilds
RUN --mount=type=cache,target=/root/.cache/pip \
    pip install --progress-bar=on --upgrade pip

RUN --mount=type=cache,target=/root/.cache/pip \
    pip install --progress-bar=on .

EXPOSE 8501 8000

# Default to streamlit app; compose will override for API
CMD ["streamlit", "run", "src/versailles_agent/apps/streamlit/MultiAgentApp.py", "--server.address=0.0.0.0", "--server.port=8501"]


