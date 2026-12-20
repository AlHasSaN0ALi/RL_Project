# FleetMind AI v2 — GHCR Submission Container (kind: web, CPU-only, non-root, read-only rootfs)
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONHASHSEED=1001 \
    OMP_NUM_THREADS=1 \
    MKL_NUM_THREADS=1 \
    OPENBLAS_NUM_THREADS=1 \
    HOME=/tmp \
    HF_HOME=/tmp/hf \
    MPLCONFIGDIR=/tmp/mpl \
    XDG_CACHE_HOME=/tmp/cache \
    TORCH_HOME=/tmp/torch \
    NUMBA_CACHE_DIR=/tmp/numba \
    STREAMLIT_BROWSER_GATHER_USAGE_STATS=false \
    FLEETMIND_DATA_DIR=/data \
    FLEETMIND_OUT_DIR=/out

WORKDIR /app

# Install CPU-only PyTorch first, then exact pinned dependencies
RUN pip install --no-cache-dir torch==2.5.1 --index-url https://download.pytorch.org/whl/cpu \
    && pip install --no-cache-dir \
        numpy==2.1.3 \
        gymnasium==1.0.0 \
        pandas==2.2.3 \
        matplotlib==3.9.2 \
        streamlit==1.41.1

# Bake code, trained CTDE MAPPO weights, precomputed benchmark results, and docs into /app
COPY fleetmind/ /app/fleetmind/
COPY models/ /app/models/
COPY results/ /app/results/
COPY app.py /app/app.py
COPY requirements.txt /app/requirements.txt
COPY README.md /app/README.md

EXPOSE 8501

# Drop privileges to non-root user
RUN useradd -m -u 10001 runner
USER runner

# Single zero-argument entrypoint: serves Streamlit on 0.0.0.0:8501, health path `/`
ENTRYPOINT ["streamlit", "run", "/app/app.py", \
            "--server.address=0.0.0.0", "--server.port=8501", \
            "--server.headless=true", "--browser.gatherUsageStats=false"]
