"""
OpenAI-compatible transcription endpoint
POST /v1/audio/transcriptions
POST /v1/audio/translations
"""

import os
import tempfile
import logging
import time
import asyncio
from pathlib import Path
from typing import Optional, List
from fastapi import (
    APIRouter,
    UploadFile,
    File,
    Form,
    Depends,
    Request,
    HTTPException,
)
from fastapi.responses import JSONResponse, PlainTextResponse

from app.schemas import (
    ResponseFormat,
    OpenAIErrorDetail,
    OpenAIErrorResponse,
)
from app.services.asr_service import ASRService
from app.queue import run_in_queue
from app.config import settings

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/v1/audio", tags=["Audio"])

# Model mapping: OpenAI model names to internal model names
MODEL_MAPPING = {
    "whisper-1": os.getenv("OPENAI_WHISPER1_MODEL", "parakeet-tdt-0.6b-v3"),
    "parakeet-tdt-0.6b-v3": "parakeet-tdt-0.6b-v3",
    "parakeet-tdt-0.6b": "parakeet-tdt-0.6b-v3",
    "qwen3-asr-7b": "qwen3-asr-7b",
    "qwen3-asr-3b": "qwen3-asr-3b",
    "qwen2.5-asr-7b": "qwen2.5-asr-7b",
}


def resolve_model_name(model: str) -> str:
    """Resolve OpenAI-style model names to internal names."""
    if model in MODEL_MAPPING:
        return MODEL_MAPPING[model]
    # Handle OpenAI-style aliases like "whisper-large-v3"
    if model.startswith("whisper-"):
        return settings.default_model
    # Pass through unknown models (for vLLM backend)
    return model


def create_openai_error(
    status_code: int, 
    message: str, 
    error_type: str = "invalid_request_error",
    param: Optional[str] = None,
    code: Optional[str] = None,
) -> JSONResponse:
    """Create OpenAI-compatible error response."""
    error = OpenAIErrorResponse(
        error=OpenAIErrorDetail(
            message=message,
            type=error_type,
            param=param,
            code=code,
        )
    )
    return JSONResponse(
        status_code=status_code,
        content=error.model_dump(),
    )


@router.post("/transcriptions")
async def create_transcription(
    request: Request,
    file: UploadFile = File(..., description="Audio file to transcribe"),
    model: str = Form("parakeet-tdt-0.6b-v3", description="Model ID"),
    language: Optional[str] = Form(None, description="ISO-639-1 language code"),
    prompt: Optional[str] = Form(None, description="Optional prompt"),
    response_format: str = Form("json", description="Output format: json, text, verbose_json, srt, vtt"),
    temperature: float = Form(0.0, ge=0.0, le=1.0, description="Sampling temperature"),
    diarize: Optional[bool] = Form(None, description="Enable speaker diarization"),
    enable_diarization: Optional[bool] = Form(None, description="Alias for diarize"),
    num_speakers: Optional[int] = Form(None, description="Exact number of speakers"),
    min_speakers: Optional[int] = Form(None, description="Minimum number of speakers"),
    max_speakers: Optional[int] = Form(None, description="Maximum number of speakers"),
):
    """
    Transcribe audio into text.

    OpenAI-compatible endpoint: POST /v1/audio/transcriptions
    
    Args:
        file: Audio file (WAV, MP3, M4A, FLAC, OGG, WEBM
        model: Model ID
        language: ISO-639-1 language code
        prompt: Optional prompt
        response_format: json, text, verbose_json, srt, vtt, tsv
        temperature: Sampling temperature (0.0 = greedy)
        diarize: Enable speaker diarization
        enable_diarization: Alias for diarize
        num_speakers: Exact number of speakers
        min_speakers: Minimum number of speakers
        max_speakers: Maximum number of speakers
    """
    temp_audio_path = None
    request_started = time.time()

    try:
        # Validate response format
        try:
            resp_format = ResponseFormat(response_format.lower())
        except ValueError:
            return create_openai_error(
                400,
                f"Invalid response_format: {response_format}. "
                f"Supported: json, text, verbose_json, srt, vtt",
            )

        # Resolve model
        actual_model = resolve_model_name(model)
        logger.info(f"Using model: {actual_model} (from: {model})")

        # Resolve diarization toggle
        should_diarize = settings.enable_diarization_default
        if diarize is not None or enable_diarization is not None:
            should_diarize = (diarize is True) or (enable_diarization is True)

        # Save uploaded file to temporary location
        file_ext = Path(file.filename).suffix if file.filename else ".wav"
        with tempfile.NamedTemporaryFile(delete=False, suffix=file_ext) as temp_file:
            temp_audio_path = temp_file.name
            content = await file.read()
            temp_file.write(content)

        # Check file size
        file_size_mb = len(content) / (1024 * 1024)
        if file_size_mb > settings.max_file_size_mb:
            return create_openai_error(
                413,
                f"File too large ({file_size_mb:.1f}MB). "
                f"Maximum allowed: {settings.max_file_size_mb}MB.",
                code="file_too_large",
            )

        logger.info(
            f"Processing audio: {file.filename} ({file_size_mb:.1f}MB), "
            f"model: {actual_model}, diarize: {should_diarize}"
        )

        # Run transcription in the GPU queue
        result = await run_in_queue(
            _run_transcription,
            audio_path=temp_audio_path,
            model_name=actual_model,
            language=language,
            diarize=should_diarize,
            num_speakers=num_speakers,
            min_speakers=min_speakers,
            max_speakers=max_speakers,
        )

        # Format response
        formatted_response = ASRService.format_response(
            result=result,
            response_format=response_format,
        )

        logger.info(
            f"Transcription completed in {time.time() - request_started:.2f}s, "
            f"format: {response_format}, "
            f"segments: {len(result.get('segments', []))}"
        )

        # Return appropriate response type
        if response_format == "text":
            return PlainTextResponse(content=formatted_response)
        elif response_format in ("srt", "vtt", "tsv"):
            return PlainTextResponse(content=formatted_response, media_type="text/plain")
        else:
            return JSONResponse(content=formatted_response)

    except HTTPException as e:
        return create_openai_error(e.status_code, e.detail)
    except Exception as e:
        logger.error(f"Transcription error: {e}", exc_info=True)
        return create_openai_error(
            500, f"Internal server error: {str(e)}", error_type="server_error")
    finally:
        # Clean up temp file
        if temp_audio_path and os.path.exists(temp_audio_path):
            try:
                os.unlink(temp_audio_path)
            except Exception as e:
                logger.warning(f"Failed to delete temp file: {e}")


def _run_transcription(
    audio_path: str,
    model_name: str,
    language: Optional[str],
    diarize: bool,
    num_speakers: Optional[int],
    min_speakers: Optional[int],
    max_speakers: Optional[int],
) -> dict:
    """
    Blocking transcription function that runs in thread pool."""
    return ASRService.transcribe(
        audio_path=audio_path,
        model_name=model_name,
        language=language,
        diarize=diarize,
        num_speakers=num_speakers,
        min_speakers=min_speakers,
        max_speakers=max_speakers,
        include_word_timestamps=True,
    )


@router.post("/translations")
async def create_translation(
    request: Request,
    file: UploadFile = File(..., description="Audio file to translate"),
    model: str = Form("parakeet-tdt-0.6b-v3", description="Model ID"),
    prompt: Optional[str] = Form(None, description="Optional prompt"),
    response_format: str = Form("json", description="Output format"),
    temperature: float = Form(0.0, ge=0.0, le=1.0, description="Sampling temperature"),
):
    """
    Translate audio into English.

    OpenAI-compatible endpoint: POST /v1/audio/translations
    
    Note: Parakeet does not support direct translation.
    This returns transcription of the input language.
    """
    # Parakeet doesn't support direct translation, so we just transcribe
    logger.warning("Translation endpoint called but Parakeet doesn't support direct translation; returning transcription.")
    
    return await create_transcription(
        request=request,
        file=file,
        model=model,
        language=None,
        prompt=prompt,
        response_format=response_format,
        temperature=temperature,
        diarize=False,
        enable_diarization=False,
        num_speakers=None,
        min_speakers=None,
        max_speakers=None,
    )
