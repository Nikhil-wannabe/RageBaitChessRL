FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PORT=8000 \
    STOCKFISH_PATH=/usr/games/stockfish \
    STOCKFISH_POOL_SIZE=4 \
    MAX_SESSIONS=64 \
    SESSION_TTL_SEC=1800 \
    DEVICE=cpu

RUN apt-get update && apt-get install -y --no-install-recommends \
    stockfish \
    curl \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Install CPU-only PyTorch first to avoid multi-GB CUDA wheel bloat, then runtime deps
RUN pip install --no-cache-dir \
    --index-url https://download.pytorch.org/whl/cpu \
    torch==2.14.1 \
    && pip install --no-cache-dir \
    "python-chess>=1.11.2" \
    "numpy>=2.0.0" \
    "fastapi>=0.168.0" \
    "uvicorn>=0.57.0" \
    "httpx>=0.28.0"

COPY src/ ./src/
COPY server.py ./server.py
COPY web/ ./web/
COPY models/ragebait_policy_cycle_3.pt ./models/ragebait_policy_cycle_3.pt
COPY data/*.json ./data/

RUN useradd --create-home --shell /bin/bash appuser \
    && chown -R appuser:appuser /app

USER appuser

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
    CMD sh -c 'curl -fsS http://localhost:${PORT:-8000}/api/health || exit 1'

CMD ["sh", "-c", "exec uvicorn server:app --host 0.0.0.0 --port ${PORT:-8000} --workers 1"]
