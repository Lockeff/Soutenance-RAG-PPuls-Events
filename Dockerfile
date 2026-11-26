FROM python:3.12-slim
COPY --from=ghcr.io/astral-sh/uv:0.12.11 /uv /usr/local/bin/uv
WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*
COPY pyproject.toml requirements.txt README.md uv.lock ./
RUN uv sync --locked --no-install-project --no-dev
ENV PATH="/app/.venv/bin:$PATH" PYTHONUNBUFFERED=1
COPY scripts/ ./scripts/
EXPOSE 8000
CMD ["uvicorn","scripts.api:app","--host","0.0.0.0","--port","8000"]
