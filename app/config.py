"""
Configuration for Parakeet ASR Service
"""

import os
from typing import Optional, List
from pydantic_settings import BaseSettings
from functools import lru_cache


class Settings(BaseSettings):
    # Server
    host: str = os.getenv("HOST", "0.0.0.0")
    port: int = int(os.getenv("PORT", "8090"))

    # Models
    default_model: str = os.getenv("DEFAULT_MODEL", "parakeet-tdt-0.6b-v3")
    model_quantization: Optional[str] = os.getenv("MODEL_QUANTIZATION", "int8")

    # ASR Backend selection
    asr_backend: str = os.getenv("ASR_BACKEND", "parakeet")

    # vLLM Backend settings
    vllm_base_url: str = os.getenv("VLLM_BASE_URL", "http://lemonade-vllm:8000/v1")
    vllm_api_key: str = os.getenv("VLLM_API_KEY", "dummy")
    vllm_model: str = os.getenv("VLLM_MODEL", "qwen3-asr-7b")

    # ONNX Runtime providers (order matters)
    ort_providers: List[str] = [
        "MIGraphXExecutionProvider",
        "ROCMExecutionProvider",
        "CPUExecutionProvider",
    ]

    # ONNX Runtime tuning
    ort_intra_threads: int = int(os.getenv("ORT_INTRA_THREADS", "4"))
    ort_inter_threads: int = int(os.getenv("ORT_INTER_THREADS", "2"))

    # Hugging Face
    hf_token: str = os.getenv("HF_TOKEN", "")
    hf_home: str = os.getenv("HF_HOME", "/models")
    hf_hub_cache: str = os.getenv("HF_HUB_CACHE", "/models")

    # Diarization
    diarization_model: str = os.getenv(
        "DIARIZATION_MODEL", "pyannote/speaker-diarization-3.1"
    )
    enable_diarization_default: bool = (
        os.getenv("ENABLE_DIARIZATION_DEFAULT", "false").lower() == "true"
    )

    # Audio processing
    max_file_size_mb: int = int(os.getenv("MAX_FILE_SIZE_MB", "2000"))

    # GPU concurrency
    gpu_concurrency: int = int(os.getenv("GPU_CONCURRENCY", "1"))

    # Temp files
    upload_dir: str = os.getenv("UPLOAD_DIR", "/tmp/uploads")


@lru_cache
def get_settings() -> Settings:
    return Settings()


settings = get_settings()
