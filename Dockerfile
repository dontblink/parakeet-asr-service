# ============================================
# Parakeet ASR Service Dockerfile
# ROCm + MIGraphX + onnxruntime + onnx-asr + Pyannote
# Base: rocm/pytorch (same as whisperx-rocm-docker)
# ============================================

# Use same base as whisperx-rocm-docker for consistency
FROM rocm/pytorch:rocm7.2_ubuntu24.04_py3.12_pytorch_release_2.10.0

ENV DEBIAN_FRONTEND=noninteractive
ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1
ENV PIP_NO_CACHE_DIR=1

# System dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg \
    libsndfile1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# CRITICAL: Force system ROCm libraries over PyTorch's internal ones
ENV LD_LIBRARY_PATH=/opt/ctranslate2/lib:/opt/rocm/lib:/opt/rocm/lib/llvm/lib:/usr/local/lib:$LD_LIBRARY_PATH

# Copy requirements first for better layer caching
COPY requirements.txt .

# Install pip packages
# Note: onnxruntime-migraphx is installed separately from AMD's wheel repo
# Note: We uninstall torchcodec at the end because:
#   1. pyannote.audio 4.0.4 lists it as a required dependency
#   2. But torchcodec has FFmpeg/PyTorch ABI incompatibility in this ROCm build
#   3. We use soundfile for audio I/O instead of torchaudio/torchcodec
#   4. pyannote.audio works without torchcodec when audio is preloaded as a dict
RUN pip install --upgrade pip && \
    pip install onnxruntime-migraphx \
        -f https://repo.radeon.com/rocm/manylinux/rocm-rel-7.2.1/ && \
    pip install -r requirements.txt && \
    pip uninstall -y torchcodec || true

# Configure Hugging Face cache to use mounted volume
ENV HF_HOME=/models
ENV HF_HUB_CACHE=/models
ENV TRANSFORMERS_CACHE=/models
ENV HF_TOKEN=${HF_TOKEN:-}

# Copy application code
COPY app/ app/

# Health check
HEALTHCHECK --interval=30s --timeout=10s --start-period=120s --retries=3 \
    CMD python3 -c "import urllib.request; urllib.request.urlopen('http://localhost:8090/health')"

EXPOSE 8090

# Start Uvicorn server
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8090"]
