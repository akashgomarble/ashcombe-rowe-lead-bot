# One image, two roles: the FastAPI back end (default) and the Streamlit front end.
FROM python:3.12-slim

COPY --from=ghcr.io/astral-sh/uv:0.8.17 /uv /usr/local/bin/uv
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy UV_NO_CACHE=1 PYTHONUNBUFFERED=1 PATH="/app/.venv/bin:$PATH"
# Non-root user created first, so files are owned by it as they are written
# (a `chown -R` afterwards would copy the whole venv into a second layer).
RUN useradd --create-home app && mkdir /app && chown app /app
WORKDIR /app
USER app

# Dependencies first (cached layer), then the project.
COPY --chown=app pyproject.toml uv.lock README.md ./
RUN uv sync --frozen --no-dev --extra web --extra tracing --extra gemini --extra groq --no-install-project
COPY --chown=app src ./src
COPY --chown=app data ./data
COPY --chown=app frontend ./frontend
RUN uv sync --frozen --no-dev --extra web --extra tracing --extra gemini --extra groq

EXPOSE 8000 8501
HEALTHCHECK --interval=30s --timeout=5s CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')" || exit 1
CMD ["uvicorn", "leadbot.api:app", "--host", "0.0.0.0", "--port", "8000"]
