"""
ASR Service - Orchestrates transcription pipeline
"""

import os
import logging
import tempfile
from pathlib import Path
from typing import Optional, Tuple, List, Dict, Any

from app.models import get_backend
from app.models.asr_types import ASRResult
from app.models.diarization import DiarizationManager, DiarizationSegment
from app.services.audio_utils import get_audio_duration, convert_to_wav
from app.services.format_utils import (
    format_json,
    format_text,
    format_srt,
    format_vtt,
    format_verbose_json,
    asr_result_to_segments,
)
from app.config import settings

logger = logging.getLogger(__name__)


class ASRService:
    """
    ASR Service - orchestrates transcription + optional diarization.
    """

    @classmethod
    def transcribe(
        cls,
        audio_path: str,
        model_name: str = "parakeet-tdt-0.6b-v3",
        language: Optional[str] = None,
        diarize: bool = False,
        num_speakers: Optional[int] = None,
        min_speakers: Optional[int] = None,
        max_speakers: Optional[int] = None,
        include_word_timestamps: bool = True,
    ) -> Dict[str, Any]:
        """
        Transcribe audio with optional diarization.
        
        Args:
            audio_path: Path to audio file
            model_name: Name of ASR model
            language: Optional language code (Parakeet auto-detects)
            diarize: Whether to run speaker diarization
            num_speakers: Exact number of speakers (if known)
            min_speakers: Minimum number of speakers
            max_speakers: Maximum number of speakers
            include_word_timestamps: Whether to return word-level timestamps
        
        Returns:
            Dict with result, duration, language, segments, words
        """
        # Get audio duration
        duration = get_audio_duration(audio_path)
        logger.info(f"Starting transcription: {audio_path}, duration={duration:.1f}s")

        # Convert to WAV if needed (for pyannote compatibility)
        # Parakeet handles many formats, but pyannote prefers WAV
        wav_path = audio_path
        if not audio_path.endswith(".wav"):
            try:
                wav_path = convert_to_wav(audio_path, mono=True)
                logger.info(f"Converted audio to WAV: {wav_path}")
            except Exception as e:
                logger.warning(f"Failed to convert to WAV: {e}, using original")
                wav_path = audio_path

        # Run ASR
        try:
            backend = get_backend()
            asr_result = backend.transcribe(
                audio=wav_path,
                model_name=model_name,
                quantization=settings.model_quantization,
            )
        except Exception as e:
            logger.error(f"ASR failed: {e}")
            # Clean up temp file
            if wav_path != audio_path and os.path.exists(wav_path):
                try:
                    os.unlink(wav_path)
                except:
                    pass
            raise

        # Convert to segments/words
        segments, words = asr_result_to_segments(asr_result)

        # Run diarization if requested
        if diarize:
            try:
                segments = cls._run_diarization(
                    audio_path=wav_path,
                    asr_segments=segments,
                    num_speakers=num_speakers,
                    min_speakers=min_speakers,
                    max_speakers=max_speakers,
                )
                # Update words with speakers from segments
                words = cls._assign_speakers_to_words(words, segments)
            except Exception as e:
                logger.error(f"Diarization failed: {e}, continuing without diarization")

        # Clean up temp file
        if wav_path != audio_path and os.path.exists(wav_path):
            try:
                os.unlink(wav_path)
            except:
                pass

        # Build result
        full_text = " ".join(seg.get("text", "").strip() for seg in segments).strip()

        result = {
            "text": full_text,
            "language": asr_result.language,
            "duration": asr_result.duration or duration,
            "segments": segments,
            "words": words if include_word_timestamps else None,
        }

        logger.info(f"Transcription complete: {len(segments)} segments, {len(words or [])} words")
        return result

    @classmethod
    def _run_diarization(
        cls,
        audio_path: str,
        asr_segments: List[Dict[str, Any]],
        num_speakers: Optional[int] = None,
        min_speakers: Optional[int] = None,
        max_speakers: Optional[int] = None,
    ) -> List[Dict[str, Any]]:
        """
        Run diarization and assign speakers to ASR segments.
        """
        if not settings.hf_token:
            logger.warning("HF_TOKEN not set, skipping diarization")
            return asr_segments

        logger.info("Running speaker diarization...")
        
        # Run diarization
        diarization_result = DiarizationManager.diarize(
            audio_path=audio_path,
            num_speakers=num_speakers,
            min_speakers=min_speakers,
            max_speakers=max_speakers,
        )

        # Assign speakers to segments
        segments_with_speakers = DiarizationManager.assign_speakers_to_segments(
            asr_segments=asr_segments,
            diarization_segments=diarization_result.segments,
        )

        return segments_with_speakers

    @classmethod
    def _assign_speakers_to_words(
        cls,
        words: List[Dict[str, Any]],
        segments: List[Dict[str, Any]],
    ) -> List[Dict[str, Any]]:
        """
        Assign speakers to words based on which segment they belong to.
        """
        if not segments or not words:
            return words

        # Sort segments by start time
        sorted_segments = sorted(segments, key=lambda x: x.get("start", 0.0))

        for word in words:
            word_start = word.get("start", 0.0)
            word_end = word.get("end", word_start)
            word_mid = (word_start + word_end) / 2

            # Find which segment contains this word
            for seg in sorted_segments:
                seg_start = seg.get("start", 0.0)
                seg_end = seg.get("end", seg_start)
                speaker = seg.get("speaker")

                if speaker and seg_start <= word_mid <= seg_end:
                    word["speaker"] = speaker
                    break

        return words

    @classmethod
    def format_response(
        cls,
        result: Dict[str, Any],
        response_format: str,
    ):
        """
        Format transcription result into requested format.
        
        Args:
            result: Transcription result from transcribe()
            response_format: One of: json, text, verbose_json, srt, vtt, tsv
        
        Returns:
            Formatted response (dict or str)
        """
        segments = result.get("segments", [])
        words = result.get("words")
        duration = result.get("duration", 0.0)
        language = result.get("language", "en")

        if response_format == "json":
            return format_json(segments)

        elif response_format == "text":
            return format_text(segments)

        elif response_format == "verbose_json":
            return format_verbose_json(
                segments=segments,
                words=words or [],
                duration=duration,
                language=language,
                task="transcribe",
            )

        elif response_format == "srt":
            return format_srt(segments)

        elif response_format == "vtt":
            return format_vtt(segments)

        elif response_format == "tsv":
            from app.services.format_utils import format_tsv
            return format_tsv(segments)

        else:
            logger.warning(f"Unknown response format: {response_format}, using json")
            return format_json(segments)
