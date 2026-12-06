FROM python:3.12-slim
WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 LOANPILOT_HOME=/app LOANPILOT_TRACE_DIR=/app/traces
COPY pyproject.toml README.md ./
COPY src ./src
COPY data ./data
COPY models ./models
COPY web ./web
RUN pip install --no-cache-dir . && useradd -m app && mkdir -p /app/traces && chown -R app /app
USER app
EXPOSE 8000
HEALTHCHECK CMD python -c "import urllib.request;urllib.request.urlopen('http://localhost:8000/health')" || exit 1
CMD ["uvicorn", "loanpilot.api:app", "--host", "0.0.0.0", "--port", "8000"]
