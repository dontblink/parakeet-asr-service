"""
Diarization Model Loading for Pyannote
"""

import os
import threading
import logging
from typing import Optional, List, Dict, Any, Tuple

import numpy as np
import torch

from app.config import settings

logger = logging.getLogger(__name__)

# Set HF cache directories
os.environ["HF_HOME"] = settings.hf_home
os.environ["HF_HUB_CACHE"] = settings.hf_hub_cache
os.environ["TRANSFORMERS_CACHE"] = settings.hf_hub_cache


class DiarizationSegment:
    """Segment from diarization with speaker label"""
    def __init__(
        self,
        start: float,
        end: float,
        speaker: str,
    ):
        self.start = start
        self.end = end
        self.speaker = speaker

    def to_dict(self) -> Dict[str, Any]:
        return {
            "start": self.start,
            "end": self.end,
            "speaker": self.speaker,
        }


class DiarizationResult:
    """Full diarization result"""
    def __init__(
        self,
        segments: List[DiarizationSegment],
    ):
        self.segments = segments


class DiarizationManager:
    """Manages Pyannote diarization pipeline lifecycle."""

    _pipeline = None
    _lock = threading.Lock()
    _device: Optional[str] = None

    @classmethod
    def _get_device(cls) -> str:
        """Get the best available device"""
        if cls._device is not None:
            return cls._device
        
        # Check for CUDA (ROCm appears as CUDA in PyTorch)
        if torch.cuda.is_available():
            cls._device = "cuda"
            logger.info(f"Using CUDA/ROCm device: {torch.cuda.get_device_name(0)}")
            return cls._device
        
        # Fallback to CPU
        cls._device = "cpu"
        logger.warning("CUDA/ROCm not available, falling back to CPU")
        return cls._device

    @classmethod
    def get_pipeline(cls):
        """
        Load or get cached Pyannote diarization pipeline.
        
        Requires HF_TOKEN with accepted user agreements on:
        - pyannote/speaker-diarization-3.1
        - pyannote/segmentation-3.0
        """
        if cls._pipeline is not None:
            return cls._pipeline

        if not settings.hf_token:
            logger.warning("HF_TOKEN not set - diarization will not work")
            raise ValueError(
                "HF_TOKEN not set. Set the HF_TOKEN environment variable "
                "and accept user agreements on HuggingFace for "
                "pyannote/speaker-diarization-3.1 and pyannote/segmentation-3.0"
            )

        with cls._lock:
            if cls._pipeline is not None:
                return cls._pipeline

            logger.info(f"Loading diarization pipeline: {settings.diarization_model}")
            
            # Import lazily
            from pyannote.audio import Pipeline

            # Set HF token
            os.environ["HF_TOKEN"] = settings.hf_token

            # Load pipeline
            # Note: pyannote.audio 4.x renamed use_auth_token parameter is deprecated, use token= instead
            pipeline = Pipeline.from_pretrained(
                settings.diarization_model,
                token=settings.hf_token,
            )

            # Move to device
            device = cls._get_device()
            pipeline = pipeline.to(torch.device(device))

            cls._pipeline = pipeline
            logger.info(f"Diarization pipeline loaded on {device}")
            return pipeline

    @classmethod
    def clear_gpu_cache(cls):
        """Clear GPU memory cache"""
        if torch.cuda.is_available():
            import gc
            gc.collect()
            torch.cuda.empty_cache()
            logger.debug("GPU memory cache cleared")

    @classmethod
    def diarize(
        cls,
        audio_path: str,
        num_speakers: Optional[int] = None,
        min_speakers: Optional[int] = None,
        max_speakers: Optional[int] = None,
    ) -> DiarizationResult:
        """
        Run speaker diarization on audio file.
        
        Args:
            audio_path: Path to audio file
            num_speakers: Exact number of speakers (if known)
            min_speakers: Minimum number of speakers
            max_speakers: Maximum number of speakers
        
        Returns:
            DiarizationResult with speaker segments
        """
        pipeline = cls.get_pipeline()

        # Build diarization parameters
        diarize_params: Dict[str, Any] = {}
        if num_speakers is not None:
            diarize_params["num_speakers"] = num_speakers
            logger.info(f"Diarization with exact speaker count: {num_speakers}")
        else:
            if min_speakers is not None:
                diarize_params["min_speakers"] = min_speakers
            if max_speakers is not None:
                diarize_params["max_speakers"] = max_speakers
            logger.info(f"Diarization with speaker range: {min_speakers}-{max_speakers}")

        # Run diarization
        # Note: Preload audio with soundfile to bypass torchcodec entirely
        # torchcodec has FFmpeg version incompatibility with this ROCm PyTorch build
        # torchaudio 2.10 in this build also depends on torchcodec, so use soundfile instead
        logger.info(f"Running diarization on: {audio_path}")
        import soundfile as sf
        data, sample_rate = sf.read(audio_path, dtype='float32')
        
        import torch
        # soundfile returns (samples, channels), convert to (channels, samples) for pyannote
        if len(data.shape) == 1:
            # Mono audio
            waveform = torch.from_numpy(data).unsqueeze(0)
        else:
            # Multi-channel audio
            waveform = torch.from_numpy(data).t()
        
        # pyannote.audio expects (channels, samples) format
        # Pass as dict to bypass torchcodec audio loading
        diarization = pipeline(
            {"waveform": waveform, "sample_rate": sample_rate},
            **diarize_params
        )

        # Convert to our format
        segments: List[DiarizationSegment] = []
        
        # Check if diarization has exclusive_speaker_diarization attribute
        if hasattr(diarization, "exclusive_speaker_diarization"):
            diarization_segments = diarization.exclusive_speaker_diarization
            logger.info("Using exclusive_speaker_diarization")
        else:
            diarization_segments = diarization

        # Extract segments
        for turn, _, speaker in diarization_segments.itertracks(yield_label=True):
            # pyannote.audio 4.x already returns labels like "SPEAKER_00", "SPEAKER_01"
            # Don't add another SPEAKER_ prefix
            segments.append(DiarizationSegment(
                start=turn.start,
                end=turn.end,
                speaker=str(speaker),
            ))

        logger.info(f"Diarization complete: {len(segments)} speaker segments")
        
        # Clean up
        cls.clear_gpu_cache()

        return DiarizationResult(segments=segments)

    @classmethod
    def assign_speakers_to_segments(
        cls,
        asr_segments: List[Dict[str, Any]],
        diarization_segments: List[DiarizationSegment],
    ) -> List[Dict[str, Any]]:
        """
        Assign speakers to ASR segments using overlap-based algorithm.
        
        Args:
            asr_segments: List of ASR segment dicts with "start" and "end"
            diarization_segments: List of DiarizationSegment from diarization
        
        Returns:
            ASR segments with "speaker" field added
        """
        if not diarization_segments:
            logger.warning("No diarization segments available")
            return asr_segments

        # Sort diarization segments by start time
        dia_segs = sorted(diarization_segments, key=lambda x: x.start)

        for seg in asr_segments:
            seg_start = seg.get("start", 0.0)
            seg_end = seg.get("end", seg_start)
            speaker_overlap: Dict[str, float] = {}

            # Find overlapping diarization segments
            for dia in dia_segs:
                # Calculate intersection
                overlap_start = max(seg_start, dia.start)
                overlap_end = min(seg_end, dia.end)
                overlap = overlap_end - overlap_start

                if overlap > 0:
                    speaker = dia.speaker
                    speaker_overlap[speaker] = speaker_overlap.get(speaker, 0.0) + overlap

            if speaker_overlap:
                # Assign speaker with most overlap
                best_speaker = max(speaker_overlap.items(), key=lambda x: x[1])[0]
                seg["speaker"] = best_speaker
            else:
                # No overlap - fallback to nearest speaker
                if dia_segs:
                    seg_mid = (seg_start + seg_end) / 2
                    nearest = min(
                        dia_segs,
                        key=lambda x: abs(((x.start + x.end) / 2) - seg_mid)
                    )
                    seg["speaker"] = nearest.speaker

        return asr_segments
