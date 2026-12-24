FROM python:3.12-slim-bookworm

ENV HOME=/tmp \
    PORT=7860 \
    HOST=0.0.0.0 \
    STOCKFISH_PATH=/usr/games/stockfish \
    STOCKFISH_POOL_WORKERS=2 \
    STOCKFISH_POOL_SIZE=2 \
    TORCH_NUM_THREADS=2 \
    OMP_NUM_THREADS=2 \
    MKL_NUM_THREADS=2 \
    OPENBLAS_NUM_THREADS=2 \
    XDG_CACHE_HOME=/tmp/.cache \
    TORCH_HOME=/tmp/.cache/torch \
    TMPDIR=/tmp \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    MAX_SESSIONS=64 \
    SESSION_TTL_SEC=1800 \
    DEVICE=cpu \
    PATH="/usr/games:${PATH}"

RUN apt-get update && apt-get install -y --no-install-recommends \
    stockfish \
    && rm -rf /var/lib/apt/lists/* \
    && printf 'uci\nquit\n' | /usr/games/stockfish | grep -q '^uciok$'

RUN useradd -m -u 1000 user \
    && mkdir -p /app \
    && chown 1000:1000 /app

WORKDIR /app

# Install CPU-only PyTorch first (largest, least-volatile layer)
RUN pip install --no-cache-dir \
    --index-url https://download.pytorch.org/whl/cpu \
    torch==2.14.1

# Install minimal pinned CPU runtime dependencies before copying app code
COPY --chown=1000:1000 requirements-hf.txt ./requirements-hf.txt
RUN pip install --no-cache-dir -r requirements-hf.txt

# Copy minimal runtime assets in least-volatile order (owned by UID 1000)
COPY --chown=1000:1000 models/ragebait_policy_cycle_3.pt ./models/ragebait_policy_cycle_3.pt
COPY --chown=1000:1000 data/humiliation_corpus.json data/transcript_corpus.json ./data/
COPY --chown=1000:1000 web/ ./web/
COPY --chown=1000:1000 src/ ./src/
COPY --chown=1000:1000 server.py ./server.py

USER 1000

EXPOSE 7860

HEALTHCHECK --interval=30s --timeout=5s --start-period=30s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:7860/api/health', timeout=3)"

CMD ["sh", "-c", "exec uvicorn server:app --host 0.0.0.0 --port ${PORT:-7860} --workers 1 --proxy-headers --forwarded-allow-ips='*' --limit-concurrency 128 --timeout-graceful-shutdown 6"]
