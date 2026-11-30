FROM nvidia/cuda:13.2.0-devel-ubuntu24.04

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    HF_HOME=/models/huggingface \
    HS_CATALOG_PATH=/app/harmonized-system.csv

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
        python3 \
        python3-pip \
        python3-dev \
        python3-venv \
        build-essential \
        libgl1 \
        libglib2.0-0 \
        curl \
    && rm -rf /var/lib/apt/lists/* \
    && ln -s /usr/bin/python3 /usr/local/bin/python

RUN python -m venv /opt/venv
ENV PATH="/opt/venv/bin:${PATH}"

COPY deps.txt ./
RUN python -m pip install --no-cache-dir --upgrade pip setuptools wheel \
    && python -m pip install --no-cache-dir -r deps.txt

# The CUDA 11.8 Paddle wheel and CUDA 13.2 Torch dependencies share the
# libnccl.so.2 path. Reinstall Torch 2.15.0's NCCL after both are installed.
RUN PIP_NO_CACHE_DIR=1 python -m pip install --force-reinstall --no-deps nvidia-nccl-cu13==2.30.7
RUN python -m pip check && python -c 'import torch; import paddle'

COPY AI ./AI
COPY server ./server
COPY scripts ./scripts
COPY harmonized-system.csv document.md ./

RUN mkdir -p /app/output /app/logs /models/huggingface

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=10s --start-period=30s --retries=3 \
    CMD curl --fail http://127.0.0.1:8000/api/v1/health || exit 1

CMD ["python", "-m", "uvicorn", "server.app:app", "--host", "0.0.0.0", "--port", "8000"]
