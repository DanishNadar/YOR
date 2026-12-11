# API and worker image; TORCH_INDEX selects CPU or CUDA wheels
ARG BASE_IMAGE=python:3.11-slim-bookworm
FROM ${BASE_IMAGE}

ARG TORCH_INDEX=https://download.pytorch.org/whl/cpu
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 YOR_MODEL_DIR=/models YOR_THIRD_PARTY_DIR=/opt/third_party

RUN apt-get update && apt-get install -y --no-install-recommends ffmpeg libgl1 libglib2.0-0 libgomp1 git curl && rm -rf /var/lib/apt/lists/*
RUN useradd --create-home --uid 1000 yor

WORKDIR /app
COPY pyproject.toml ./
COPY yor ./yor
RUN pip install --index-url ${TORCH_INDEX} --extra-index-url https://pypi.org/simple "torch>=2.2" torchvision \
 && pip install ".[geometry,face,ml,api]"
COPY services ./services
COPY scripts ./scripts
COPY configs ./configs

RUN mkdir -p /data /models /opt/third_party && chown -R yor /data /models /opt/third_party
USER yor
WORKDIR /app/services/api
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s CMD curl -fsS http://localhost:8000/health || exit 1
CMD ["sh", "-c", "alembic upgrade head && uvicorn app.main:app --host 0.0.0.0 --port 8000 --proxy-headers"]
