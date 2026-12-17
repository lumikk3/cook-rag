# 前端构建
FROM node:20-alpine AS web
WORKDIR /web
COPY web/package.json web/package-lock.json ./
RUN npm ci
COPY web/ ./
RUN npm run build

# 运行镜像
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

RUN apt-get update \
    && apt-get install -y --no-install-recommends curl \
    && rm -rf /var/lib/apt/lists/*

COPY pyproject.toml README.md ./
COPY src ./src
COPY scripts ./scripts
COPY config ./config
COPY data ./data
COPY --from=web /web/dist ./web/dist

RUN pip install . \
    && useradd --create-home --uid 10001 appuser \
    && chown -R appuser:appuser /app

# 模型权重不打进镜像（bge-m3/reranker/CLIP 约 8GB）：运行时挂载到 /app/models
# docker run -v "$PWD/models:/app/models:ro" ...
USER appuser

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=90s --retries=3 \
    CMD curl -fsS http://127.0.0.1:8000/readyz || exit 1

CMD ["python", "-m", "uvicorn", "cookrag.main:app", "--host", "0.0.0.0", "--port", "8000"]