FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app/src \
    DRONE_RECALL_HOST=0.0.0.0 \
    DRONE_RECALL_PORT=8000 \
    DRONE_RECALL_DB_PATH=/app/runtime/drone_part_recall.db \
    DRONE_RECALL_POLICY_PATH=/app/configs/drone_compat_policy.json \
    DRONE_RECALL_EXPORT_DIR=/app/runtime/exports

WORKDIR /app

COPY pyproject.toml requirements.txt ./
COPY configs ./configs
COPY sample_data ./sample_data
COPY src ./src
COPY tests ./tests

RUN mkdir -p /app/runtime/exports

EXPOSE 8000

HEALTHCHECK --interval=15s --timeout=3s --start-period=5s --retries=3 \
    CMD python3 -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/healthz', timeout=2).read()"

CMD ["python3", "-m", "drone_part_recall.server", "--host", "0.0.0.0", "--port", "8000"]
