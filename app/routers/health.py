"""
Health check and metrics endpoints
"""

import os
import platform
import time
import psutil
from fastapi import APIRouter

from app.queue import get_queue_metrics
from app.config import settings

router = APIRouter(tags=["Health"])


def get_gpu_info():
    """Try to get GPU info."""
    try:
        # Try PyTorch
        import torch
        if torch.cuda.is_available():
            return {
                "available": True,
                "device": torch.cuda.get_device_name(0),
                "device_count": torch.cuda.device_count(),
                "driver_version": torch.version.cuda,
            }
    except Exception:
        pass

    try:
        # Try to get ROCm info via rocm-smi
        import subprocess
        result = subprocess.run(
            ["rocm-smi", "--showid", "--showgpu", "--json"],
            capture_output=True,
            text=True,
            timeout=10,
        )
        if result.returncode == 0:
            return {"rocm_smi_output": result.stdout}
    except Exception:
        pass

    return {"available": False}


def get_memory_info():
    """Get system memory info."""
    try:
        mem = psutil.virtual_memory()
        return {
            "total": round(mem.total / (1024**3), 2),
            "available": round(mem.available / (1024**3), 2),
            "percent": mem.percent,
            "unit": "GB",
        }
    except Exception:
        return {"error": "Could not get memory info"}


@router.get("/")
async def root():
    """Root endpoint - health check"""
    return {
        "status": "running",
        "service": "Parakeet ASR Service",
        "version": "1.0.0",
    }


@router.get("/health")
async def health_check():
    """Health check endpoint for monitoring"""
    gpu_info = get_gpu_info()
    memory_info = get_memory_info()
    queue_metrics = get_queue_metrics()

    return {
        "status": "healthy",
        "service": "Parakeet ASR Service",
        "version": "1.0.0",
        "timestamp": time.time(),
        "uptime_seconds": time.time() - psutil.boot_time(),
        "gpu": gpu_info,
        "memory": memory_info,
        "queue": queue_metrics,
        "default_model": settings.default_model,
        "diarization_enabled": settings.enable_diarization_default,
    }


@router.get("/ready")
async def readiness_check():
    """Readiness probe endpoint"""
    return {
        "status": "ready",
    }


@router.get("/info")
async def system_info():
    """System information endpoint"""
    return {
        "platform": platform.platform(),
        "python_version": platform.python_version(),
        "arch": platform.machine(),
        "processor": platform.processor(),
        "uname": platform.uname()._asdict(),
        "gpu": get_gpu_info(),
        "memory": get_memory_info(),
    }


@router.get("/queue-metrics")
async def queue_metrics():
    """Queue and pipeline state (JSON)"""
    return {
        "status": "running",
        "default_model": settings.default_model,
        "queue": get_queue_metrics(),
    }
