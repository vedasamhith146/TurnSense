FROM python:3.13-slim
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 libsndfile1 && rm -rf /var/lib/apt/lists/*

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY turnsense ./turnsense
COPY frontend ./frontend
COPY tests ./tests
COPY artifacts ./artifacts

EXPOSE 8095

HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8095/api/health')" || exit 1

CMD ["uvicorn", "turnsense.server.app:app", "--host", "0.0.0.0", "--port", "8095"]
