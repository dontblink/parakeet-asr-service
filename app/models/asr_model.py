"""
ASR Model Loading for Parakeet-TDT via onnx-asr
Supports ROCm/MIGraphX execution providers
"""

import os
import threading
import logging
from typing import Optional, List, Dict, Any, Union
from pathlib import Path

import numpy as np

from app.config import settings
from app.models.asr_types import ASRSegment, ASRResult
from app.models.base_asr import BaseASRBackend

logger = logging.getLogger(__name__)

# Set HF cache directories
os.environ["HF_HOME"] = settings.hf_home
os.environ["HF_HUB_CACHE"] = settings.hf_hub_cache
os.environ["TRANSFORMERS_CACHE"] = settings.hf_hub_cache

# Lazy imports - onnx_asr may not be available in all contexts
_onnx_asr_loaded = False
_onnxruntime_loaded = False


def _ensure_onnx_asr():
    """Lazy load onnx-asr and onnxruntime"""
    global _onnx_asr_loaded, _onnxruntime_loaded
    if not _onnx_asr_loaded:
        import onnx_asr
        import onnxruntime as ort
        _onnx_asr_loaded = True
        _onnxruntime_loaded = True
    return _onnx_asr_loaded


class ASRModelManager:
    """Manages ASR model lifecycle (load, cache, inference)."""

    _instances: Dict[str, Any] = {}
    _vad_instance = None
    _lock = threading.Lock()
    _vad_lock = threading.Lock()

    @classmethod
    def _get_ort_session_options(cls):
        """Create ONNX Runtime session options"""
        import onnxruntime as ort
        sess_options = ort.SessionOptions()
        sess_options.intra_op_num_threads = settings.ort_intra_threads
        sess_options.inter_op_num_threads = settings.ort_inter_threads
        sess_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        return sess_options

    @classmethod
    def _get_providers(cls) -> List[Union[str, tuple]]:
        """Get ONNX Runtime execution providers with MIGraphX options"""
        providers = []
        import onnxruntime as ort
        
        available = ort.get_available_providers()
        logger.info(f"Available ONNX Runtime providers: {available}")

        # Try MIGraphX first (best for ROCm)
        if "MIGraphXExecutionProvider" in available:
            providers.append((
                "MIGraphXExecutionProvider",
                {
                    "device_id": "0",
                    "migraphx_fp16_enable": "1",
                    "migraphx_exhaustive_tune": "0",
                },
            ))
            logger.info("Using MIGraphXExecutionProvider")
        
        # Try ROCmExecutionProvider (deprecated but may still work)
        if "ROCMExecutionProvider" in available:
            providers.append("ROCMExecutionProvider")
            logger.info("Using ROCMExecutionProvider")
        
        # Always include CPU as fallback
        providers.append("CPUExecutionProvider")
        logger.info(f"Final provider list: {[p[0] if isinstance(p, tuple) else p for p in providers]}")
        
        return providers

    @classmethod
    def get_model(
        cls,
        model_name: str = "parakeet-tdt-0.6b-v3",
        quantization: Optional[str] = None,
    ):
        """
        Load or get cached ASR model.
        
        Args:
            model_name: onnx-asr model name (e.g., "nemo-parakeet-tdt-0.6b-v3")
            quantization: "int8", "fp16", or None
        
        Returns:
            onnx-asr model with timestamps and VAD enabled
        """
        _ensure_onnx_asr()
        import onnx_asr

        cache_key = f"{model_name}:{quantization or 'default'}"

        if cache_key in cls._instances:
            return cls._instances[cache_key]

        with cls._lock:
            if cache_key in cls._instances:
                return cls._instances[cache_key]

            logger.info(f"Loading ASR model: {model_name} (quantization={quantization})")

            # Get ORT configuration
            sess_options = cls._get_ort_session_options()
            providers = cls._get_providers()

            # Normalize model name - onnx-asr expects "nemo-" prefix
            if not model_name.startswith("nemo-"):
                model_name = f"nemo-{model_name}"

            # Load base model
            model = onnx_asr.load_model(
                model_name,
                quantization=quantization or "int8",
                sess_options=sess_options,
                providers=providers,
            )

            # Enable timestamps
            model = model.with_timestamps()
            logger.info(f"Model {model_name} loaded with timestamps enabled")

            # Enable VAD for long audio
            vad = cls.get_vad()
            model = model.with_vad(vad)
            logger.info(f"Model {model_name} loaded with Silero VAD for long audio support")

            cls._instances[cache_key] = model
            return model

    @classmethod
    def get_vad(cls):
        """Get or load Silero VAD model (uses CPU only - VAD is tiny and doesn't need GPU)"""
        _ensure_onnx_asr()
        import onnx_asr

        if cls._vad_instance is not None:
            return cls._vad_instance

        with cls._vad_lock:
            if cls._vad_instance is not None:
                return cls._vad_instance

            logger.info("Loading Silero VAD model (CPU-only for compatibility)")
            cls._vad_instance = onnx_asr.load_vad(
                "silero",
                providers=["CPUExecutionProvider"]
            )
            logger.info("Silero VAD loaded")
            return cls._vad_instance

    @classmethod
    def transcribe(
        cls,
        audio: Union[str, np.ndarray, Path],
        model_name: str = "parakeet-tdt-0.6b-v3",
        sample_rate: int = 16000,
        quantization: Optional[str] = None,
    ) -> ASRResult:
        """
        Transcribe audio using Parakeet-TDT model.
        
        Args:
            audio: Path to audio file, or numpy array (float32)
            model_name: Model to use
            sample_rate: Sample rate if audio is numpy array
            quantization: Model precision
        
        Returns:
            ASRResult with segments and timestamps
        """
        model = cls.get_model(model_name, quantization=quantization)
        
        duration = 0.0
        language = "en"  # Parakeet auto-detects among 25 languages

        # Run recognition
        if isinstance(audio, (str, Path)):
            import soundfile as sf
            waveform, sr = sf.read(str(audio), dtype="float32")
            if len(waveform.shape) > 1:
                waveform = waveform.mean(axis=1)
            duration = len(waveform) / sr
            results = model.recognize(str(audio))
        else:
            # Numpy array
            duration = len(audio) / sample_rate
            results = model.recognize(audio, sample_rate=sample_rate)

        # Convert results to our format
        segments: List[ASRSegment] = []
        
        # Check if VAD mode returned multiple segments
        if hasattr(results, "__iter__") and not isinstance(results, str):
            try:
                # Results may be an iterable of SegmentResult (VAD mode)
                for i, seg_result in enumerate(results):
                    if hasattr(seg_result, "text") and hasattr(seg_result, "start"):
                        # SegmentResult with timestamps
                        text = seg_result.text
                        start = float(seg_result.start)
                        end = float(seg_result.end)
                        tokens = getattr(seg_result, "tokens", [])
                        timestamps = getattr(seg_result, "timestamps", [])
                        logprobs = getattr(seg_result, "logprobs", [])
                        
                        segments.append(ASRSegment(
                            text=text,
                            start=start,
                            end=end,
                            tokens=tokens,
                            timestamps=timestamps,
                            logprobs=logprobs,
                        ))
            except (TypeError, AttributeError):
                # Single result (string or TimestampedResult)
                pass

        # If no segments from VAD mode, check for single result
        if not segments:
            if isinstance(results, str):
                # Simple string result (no timestamps)
                segments.append(ASRSegment(
                    text=results,
                    start=0.0,
                    end=duration,
                ))
            else:
                # TimestampedResult
                text = getattr(results, "text", "")
                tokens = getattr(results, "tokens", [])
                timestamps = getattr(results, "timestamps", [])
                logprobs = getattr(results, "logprobs", [])
                
                segments.append(ASRSegment(
                    text=text,
                    start=0.0,
                    end=duration,
                    tokens=tokens,
                    timestamps=timestamps,
                    logprobs=logprobs,
                ))

        logger.info(f"Transcription complete: {len(segments)} segments, {duration:.1f}s audio")
        
        return ASRResult(
            segments=segments,
            language=language,
            duration=duration,
        )


class ParakeetASRBackend(BaseASRBackend):
    """
    Parakeet ASR Backend using onnx-asr with ROCm/MIGraphX support.
    Implements BaseASRBackend interface.
    """

    def __init__(
        self,
        model_name: str = "parakeet-tdt-0.6b-v3",
        quantization: Optional[str] = None,
    ):
        self._model_name = model_name
        self._quantization = quantization or settings.model_quantization

    @property
    def model_name(self) -> str:
        return self._model_name

    def transcribe(
        self,
        audio: str | Path | np.ndarray,
        sample_rate: int = 16000,
        **kwargs,
    ) -> ASRResult:
        """
        Transcribe audio using Parakeet-TDT model.

        Args:
            audio: Path to audio file, or numpy array (float32)
            sample_rate: Sample rate if audio is numpy array
            **kwargs: Additional parameters (model_name, quantization override)

        Returns:
            ASRResult with segments and timestamps
        """
        model_name = kwargs.get("model_name", self._model_name)
        quantization = kwargs.get("quantization", self._quantization)

        return ASRModelManager.transcribe(
            audio=audio,
            model_name=model_name,
            sample_rate=sample_rate,
            quantization=quantization,
        )
