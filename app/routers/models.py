"""
Models endpoint - OpenAI-compatible
GET /v1/models
GET /v1/models/{model_id}
"""

import time
from fastapi import APIRouter, HTTPException

from app.schemas import OpenAIErrorDetail, OpenAIErrorResponse
from app.config import settings

router = APIRouter(prefix="/v1", tags=["Models"])

PARAKEET_MODELS = [
    {
        "id": "parakeet-tdt-0.6b-v3",
        "object": "model",
        "created": int(time.time()),
        "owned_by": "nvidia",
    },
    {
        "id": "parakeet-tdt-0.6b",
        "object": "model",
        "created": int(time.time()),
        "owned_by": "nvidia",
    },
]

VLLM_MODELS = [
    {
        "id": "qwen3-asr-7b",
        "object": "model",
        "created": int(time.time()),
        "owned_by": "qwen",
    },
    {
        "id": "qwen3-asr-3b",
        "object": "model",
        "created": int(time.time()),
        "owned_by": "qwen",
    },
    {
        "id": "qwen2.5-asr-7b",
        "object": "model",
        "created": int(time.time()),
        "owned_by": "qwen",
    },
]

WHISPER_COMPAT_MODELS = [
    {
        "id": "whisper-1",
        "object": "model",
        "created": int(time.time()),
        "owned_by": "openai",
    },
]


def get_available_models():
    """Get available models based on configured backend."""
    if settings.asr_backend == "vllm":
        return PARAKEET_MODELS + VLLM_MODELS + WHISPER_COMPAT_MODELS
    return PARAKEET_MODELS + WHISPER_COMPAT_MODELS


def create_openai_error(status_code: int, message: str, error_type: str = "invalid_request_error"):
    from fastapi.responses import JSONResponse
    error = OpenAIErrorResponse(
        error=OpenAIErrorDetail(
            message=message,
            type=error_type,
            param=None,
            code=None,
        )
    )
    return JSONResponse(
        status_code=status_code,
        content=error.model_dump(),
    )


@router.get("/models")
async def list_models():
    """
    List available models.

    OpenAI-compatible endpoint: GET /v1/models
    """
    return {
        "object": "list",
        "data": get_available_models(),
    }


@router.get("/models/{model_id}")
async def get_model(model_id: str):
    """
    Get model details.

    OpenAI-compatible endpoint: GET /v1/models/{model_id}
    """
    available = get_available_models()
    for model in available:
        if model["id"] == model_id:
            return model

    return create_openai_error(
        404,
        f"Model '{model_id}' not found",
        error_type="invalid_request_error",
    )
