FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PORT=8000

RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

RUN groupadd -r -g 10001 aegisnet \
    && useradd -r -u 10001 -g aegisnet -m -s /sbin/nologin aegisnet

WORKDIR /app/backend

COPY requirements.txt ./

RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu torch==2.15.0 \
    && pip install --no-cache-dir -r requirements.txt

COPY app ./app

RUN mkdir -p \
        /app/data/raw \
        /app/data/processed \
        /app/data/samples \
        /app/models/checkpoints \
        /app/models/embeddings \
        /app/models/versions \
        /app/experiments \
        /app/backups \
    && chown -R aegisnet:aegisnet /app

USER aegisnet

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=10s --start-period=30s --retries=3 \
    CMD python -c "import os, urllib.request; port = os.environ.get('PORT', '8000'); prefix = os.environ.get('API_V1_PREFIX', '/api/v1'); urllib.request.urlopen(f'http://127.0.0.1:{port}{prefix}/health', timeout=5).read()"

CMD ["sh", "-c", "exec uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-8000} --workers 1 --proxy-headers --forwarded-allow-ips='*'"]
