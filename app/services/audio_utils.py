"""
Audio processing utilities
"""

import os
import logging
import tempfile
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import soundfile as sf

logger = logging.getLogger(__name__)


def get_audio_duration(audio_path: str) -> float:
    """Get duration of audio file in seconds"""
    try:
        info = sf.info(audio_path)
        return info.duration
    except Exception as e:
        logger.warning(f"Failed to get duration with soundfile: {e}")
        # Fallback to ffmpeg
        try:
            import subprocess
            result = subprocess.run(
                ["ffprobe", "-v", "error", "-show_entries", "format=duration",
                 "-of", "default=noprint_wrappers=1:nokey=1", audio_path],
                capture_output=True,
                text=True,
                timeout=10,
            )
            return float(result.stdout.strip())
        except Exception as e2:
            logger.error(f"Failed to get duration: {e2}")
            return 0.0


def convert_to_wav(
    input_path: str,
    output_path: Optional[str] = None,
    target_sr: int = 16000,
    mono: bool = True,
) -> str:
    """
    Convert any audio format to WAV using ffmpeg.
    
    Args:
        input_path: Path to input audio file
        output_path: Path to output WAV file (auto-generated if None)
        target_sr: Target sample rate (16kHz for ASR)
        mono: Convert to mono
    
    Returns:
        Path to converted WAV file
    """
    if output_path is None:
        suffix = Path(input_path).suffix
        with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as f:
            output_path = f.name

    # Build ffmpeg command
    cmd = [
        "ffmpeg",
        "-i", input_path,
        "-ar", str(target_sr),
        "-ac", "1" if mono else "2",
        "-acodec", "pcm_s16le",
        "-y",  # Overwrite
        output_path,
    ]

    logger.info(f"Converting audio: {input_path} -> {output_path}")
    
    import subprocess
    try:
        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=120,
        )
        if result.returncode != 0:
            logger.error(f"ffmpeg conversion failed: {result.stderr}")
            raise RuntimeError(f"Audio conversion failed: {result.stderr}")
    except subprocess.TimeoutExpired:
        logger.error("ffmpeg conversion timed out")
        raise

    logger.info(f"Audio converted successfully: {output_path}")
    return output_path


def load_audio_as_numpy(
    audio_path: str,
    target_sr: int = 16000,
    mono: bool = True,
) -> Tuple[np.ndarray, int]:
    """
    Load audio file as numpy array.
    
    Args:
        audio_path: Path to audio file
        target_sr: Target sample rate
        mono: Convert to mono
    
    Returns:
        (audio_data, sample_rate)
    """
    # Try soundfile first
    try:
        data, sr = sf.read(audio_path, dtype="float32")
        if len(data.shape) > 1 and mono:
            data = data.mean(axis=1)
        
        # Resample if needed
        if sr != target_sr:
            logger.info(f"Resampling from {sr} to {target_sr}")
            # Use librosa or samptab for resampling
            try:
                import librosa
                data = librosa.resample(data, orig_sr=sr, target_sr=target_sr)
                sr = target_sr
            except ImportError:
                logger.warning("librosa not available, skipping resample")
        
        return data, sr
    except Exception as e:
        logger.warning(f"Failed to load with soundfile: {e}")
        # Fallback: convert to WAV first
        wav_path = convert_to_wav(audio_path, target_sr=target_sr, mono=mono)
        try:
            data, sr = sf.read(wav_path, dtype="float32")
            if len(data.shape) > 1 and mono:
                data = data.mean(axis=1)
            # Clean up temp file
            if wav_path != audio_path:
                try:
                    os.unlink(wav_path)
                except:
                    pass
            return data, sr
        except:
            # Clean up temp file
            if wav_path != audio_path:
                try:
                    os.unlink(wav_path)
                except:
                    pass
            raise


def save_audio(
    audio_path: str,
    data: np.ndarray,
    sample_rate: int = 16000,
) -> None:
    """Save numpy array as audio file"""
    sf.write(audio_path, data, sample_rate)
    logger.info(f"Saved audio: {audio_path}")
