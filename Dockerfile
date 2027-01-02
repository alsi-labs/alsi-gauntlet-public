# ALSI Labs Reproducible Benchmark Container (v4.6.2 — 15/15 ONNX Suites, RFC 8785 JCS)
# CPU by default; optional GPU inference via `--build-arg DEVICE=gpu`.
#
# Build:
#   docker build -t alsi/gauntlet:4.6.2 .
# Run (auto-downloads SHA-256-verified ONNX weights from Hugging Face):
#   docker run --rm alsi/gauntlet:4.6.2 --suite S02 --seeds 0-4
#   docker run --rm alsi/gauntlet:4.6.2 --suite S03 --seeds 0-4
#   docker run --rm alsi/gauntlet:4.6.2 --suite S01 --seeds 0-4
#   docker run --rm alsi/gauntlet:4.6.2 --suite S05 --seeds 0-4
#   docker run --rm alsi/gauntlet:4.6.2 --suite S07 --seeds 0-49

FROM python:3.12-slim-bookworm

ARG DEVICE=cpu
ENV PYTHONUNBUFFERED=1 \
    OMP_NUM_THREADS=1 \
    OPENBLAS_NUM_THREADS=1 \
    MKL_NUM_THREADS=1 \
    MUJOCO_GL=osmesa \
    HF_HUB_DISABLE_TELEMETRY=1

RUN apt-get update && apt-get install -y --no-install-recommends \
    libosmesa6 \
    libgl1 \
    libglib2.0-0 \
    openssl \
    ca-certificates \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /workspace

RUN pip install --no-cache-dir \
    numpy==2.6.0 \
    pillow==12.3.0 \
    pyyaml==6.0.2 \
    mujoco==4.2.0 \
    cryptography==44.0.0 && \
    if [ "$DEVICE" = "gpu" ]; then \
      pip install --no-cache-dir onnxruntime-gpu==1.20.1; \
    else \
      pip install --no-cache-dir onnxruntime==1.32.0; \
    fi

COPY . /workspace

# Verify locks and Ed25519 certificate signatures (both cryptography + OpenSSL) at build time
RUN bash verify_locks.sh && python3 verify_cert.py --all && python3 verify_cert.py --all --force-openssl

ENTRYPOINT ["python3", "-m", "repro.run_suite"]
CMD ["--suite", "S03", "--seeds", "0-4"]
