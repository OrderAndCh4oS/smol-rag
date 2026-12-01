FROM python:3.12-slim-bookworm

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

RUN useradd --create-home --shell /bin/bash appuser

COPY pyproject.toml LICENSE README.md ./
COPY src/ src/
COPY examples/docs/ examples/docs/

RUN pip install --upgrade pip && pip install . \
    && mkdir -p /app/data \
    && chown -R appuser:appuser /app

USER appuser

EXPOSE 8000

CMD ["uvicorn", "smol_rag.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
