FROM python:3.12-slim

COPY --from=ghcr.io/astral-sh/uv:latest /uv /usr/local/bin/uv

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    DATABASE_PATH=/data/assignment.db \
    HF_HOME=/cache/huggingface

COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-dev

COPY app/__init__.py app/ml.py ./app/
RUN .venv/bin/python -c "from app import ml; ml.preload()"

ENV HF_HUB_OFFLINE=1

COPY app ./app

RUN mkdir -p /data

EXPOSE 8000

CMD [".venv/bin/uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
