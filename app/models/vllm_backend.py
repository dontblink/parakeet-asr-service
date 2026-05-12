"""
vLLM ASR Backend
Uses vLLM's OpenAI-compatible audio API for transcription
Supports Qwen3-ASR and similar multimodal ASR models
"""

import os
import logging
import threading
import tempfile
from typing import Optional, List, Dict, Any, Union
from pathlib import Path

import numpy as np
import soundfile as sf

from app.config import settings
from app.models.asr_types import ASRSegment, ASRResult
from app.models.base_asr import BaseASRBackend

logger = logging.getLogger(__name__)


class VLLMASRBackend(BaseASRBackend):
    """
    vLLM ASR Backend using OpenAI-compatible API.
    Works with Qwen3-ASR and similar models served via Lemonade vLLM.
    """

    _client_instance = None
    _client_lock = threading.Lock()

    def __init__(
        self,
        model_name: Optional[str] = None,
        base_url: Optional[str] = None,
        api_key: Optional[str] = None,
    ):
        self._model_name = model_name or settings.vllm_model
        self._base_url = base_url or settings.vllm_base_url
        self._api_key = api_key or settings.vllm_api_key
        self._client = None

    @property
    def model_name(self) -> str:
        return self._model_name

    def _get_client(self):
        """Lazy-load OpenAI client for vLLM."""
        if self._client is not None:
            return self._client

        with VLLMASRBackend._client_lock:
            if VLLMASRBackend._client_instance is not None:
                self._client = VLLMASRBackend._client_instance
                return self._client

            try:
                from openai import OpenAI

                logger.info(f"Creating OpenAI client for vLLM: {self._base_url}")
                client = OpenAI(
                    base_url=self._base_url,
                    api_key=self._api_key,
                )
                VLLMASRBackend._client_instance = client
                self._client = client
                return client
            except ImportError:
                raise RuntimeError(
                    "openai package not installed. "
                    "Install it with: pip install openai>=1.0.0"
                )

    def _load_audio(
        self,
        audio: Union[str, Path, np.ndarray],
        sample_rate: int = 16000,
    ) -> tuple[np.ndarray, int, float]:
        """
        Load audio from various formats.

        Returns:
            (waveform, sample_rate, duration)
        """
        if isinstance(audio, (str, Path)):
            waveform, sr = sf.read(str(audio), dtype="float32")
            if len(waveform.shape) > 1:
                waveform = waveform.mean(axis=1)
            duration = len(waveform) / sr
            return waveform, sr, duration
        else:
            duration = len(audio) / sample_rate
            return audio, sample_rate, duration

    def _estimate_timestamps(
        self,
        text: str,
        duration: float,
    ) -> List[Dict[str, Any]]:
        """
        Estimate timestamps for text when native timestamps aren't available.
        Uses approximate speaking rate to estimate word boundaries.

        Note: This is a fallback. For better accuracy, use VAD segmentation.
        """
        words = text.split()
        if not words:
            return []

        approx_words_per_second = 2.5
        estimated_segment_count = max(1, min(len(words) // 10, int(duration / 30)))

        if estimated_segment_count <= 1:
            return [{
                "text": text,
                "start": 0.0,
                "end": duration,
                "words": words,
            }]

        words_per_segment = len(words) // estimated_segment_count
        segments = []
        segment_duration = duration / estimated_segment_count

        for i in range(estimated_segment_count):
            start_idx = i * words_per_segment
            if i == estimated_segment_count - 1:
                end_idx = len(words)
            else:
                end_idx = (i + 1) * words_per_segment

            segment_words = words[start_idx:end_idx]
            segment_text = " ".join(segment_words)

            segments.append({
                "text": segment_text,
                "start": i * segment_duration,
                "end": (i + 1) * segment_duration,
                "words": segment_words,
            })

        return segments

    def transcribe(
        self,
        audio: Union[str, Path, np.ndarray],
        sample_rate: int = 16000,
        **kwargs,
    ) -> ASRResult:
        """
        Transcribe audio using vLLM's OpenAI-compatible audio API.

        Args:
            audio: Path to audio file, or numpy array (float32)
            sample_rate: Sample rate if audio is numpy array
            **kwargs: Additional parameters (model_name, language, temperature)

        Returns:
            ASRResult with segments and timestamps
        """
        client = self._get_client()
        model = kwargs.get("model_name", self._model_name)
        language = kwargs.get("language", "en")
        temperature = kwargs.get("temperature", 0.0)

        waveform, sr, duration = self._load_audio(audio, sample_rate)

        temp_file = None
        try:
            if isinstance(audio, (str, Path)):
                audio_file = str(audio)
            else:
                temp_file = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
                temp_file.close()
                sf.write(temp_file.name, waveform, sr)
                audio_file = temp_file.name

            logger.info(
                f"Transcribing via vLLM: model={model}, "
                f"duration={duration:.1f}s, file={audio_file}"
            )

            try:
                with open(audio_file, "rb") as f:
                    transcript = client.audio.transcriptions.create(
                        model=model,
                        file=f,
                        language=language,
                        response_format="verbose_json",
                        temperature=temperature,
                    )
            except Exception as e:
                logger.error(f"vLLM transcription failed: {e}")
                raise

            segments: List[ASRSegment] = []

            if hasattr(transcript, "segments") and transcript.segments:
                logger.info(f"vLLM returned {len(transcript.segments)} segments with timestamps")
                for seg in transcript.segments:
                    seg_dict = seg if isinstance(seg, dict) else seg.__dict__
                    segments.append(ASRSegment(
                        text=seg_dict.get("text", ""),
                        start=float(seg_dict.get("start", 0.0)),
                        end=float(seg_dict.get("end", duration)),
                        tokens=seg_dict.get("tokens", []),
                    ))
            else:
                text = transcript.text if hasattr(transcript, "text") else str(transcript)
                logger.info(
                    f"vLLM returned text without timestamps, "
                    f"estimating segments (text length: {len(text)})"
                )

                estimated = self._estimate_timestamps(text, duration)
                for est in estimated:
                    segments.append(ASRSegment(
                        text=est["text"],
                        start=est["start"],
                        end=est["end"],
                    ))

            if not segments and hasattr(transcript, "text"):
                segments.append(ASRSegment(
                    text=transcript.text,
                    start=0.0,
                    end=duration,
                ))

            logger.info(
                f"vLLM transcription complete: {len(segments)} segments, "
                f"{duration:.1f}s audio"
            )

            return ASRResult(
                segments=segments,
                language=language,
                duration=duration,
            )

        finally:
            if temp_file and os.path.exists(temp_file):
                try:
                    os.unlink(temp_file)
                except:
                    pass
