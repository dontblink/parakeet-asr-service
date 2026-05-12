"""
Parakeet ASR Service
OpenAI-compatible API for Parakeet-TDT with diarization support
"""

import os
import logging
from fastapi import FastAPI

from app.config import settings
from app.routers.transcription import router as transcription_router
from app.routers.models import router as models_router
from app.routers.health import router as health_router

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)

# Ensure upload directory exists
os.makedirs(settings.upload_dir, exist_ok=True)

# Create FastAPI app
app = FastAPI(
    title="Parakeet ASR Service",
    description="OpenAI-compatible Automatic Speech Recognition API using Parakeet-TDT",
    version="1.0.0",
)


@app.on_event("startup")
async def startup_event():
    """Run on application startup."""
    logger.info("=" * 60)
    logger.info("Parakeet ASR Service Starting...")
    logger.info("=" * 60)
    logger.info(f"Default model: {settings.default_model}")
    logger.info(f"Model quantization: {settings.model_quantization}")
    logger.info(f"Diarization default: {settings.enable_diarization_default}")
    logger.info(f"Max file size: {settings.max_file_size_mb} MB")
    logger.info(f"Upload directory: {settings.upload_dir}")
    logger.info(f"GPU concurrency: {settings.gpu_concurrency}")
    logger.info(f"ORT providers: {settings.ort_providers}")
    logger.info(f"HF_HOME: {os.environ.get('HF_HOME', 'not set')}")
    logger.info(f"HF_TOKEN set: {'yes' if settings.hf_token else 'no'}")
    logger.info("=" * 60)

    # Try to detect GPU
    try:
        import torch
        if torch.cuda.is_available():
            logger.info(f"CUDA/ROCm GPU detected: {torch.cuda.get_device_name(0)}")
            logger.info(f"Number of GPUs: {torch.cuda.device_count()}")
        else:
            logger.warning("CUDA/ROCm not detected - using CPU")
    except Exception as e:
        logger.warning(f"Could not detect GPU: {e}")

    logger.info("Service ready!")


@app.on_event("shutdown")
async def shutdown_event():
    """Run on application shutdown."""
    logger.info("Parakeet ASR Service Shutting down...")
    logger.info("Service stopped.")


# Include routers
app.include_router(transcription_router)
app.include_router(models_router)
app.include_router(health_router)


if __name__ == "__main__":
    import uvicorn

    logger.info(f"Starting Uvicorn server on {settings.host}:{settings.port}")
    uvicorn.run(
        "app.main:app",
        host=settings.host,
        port=settings.port,
        log_level="info",
        reload=False,
    )
