"""
Base ASR Backend Interface
Defines the interface for ASR backends
"""

from abc import ABC, abstractmethod
from typing import Optional, List
from pathlib import Path
import numpy as np

from app.models.asr_types import ASRResult


class BaseASRBackend(ABC):
    """
    Abstract base class for ASR backends.
    All ASR backends must implement this interface.
    """

    @abstractmethod
    def transcribe(
        self,
        audio: str | Path | np.ndarray,
        sample_rate: int = 16000,
        **kwargs,
    ) -> ASRResult:
        """
        Transcribe audio to text.

        Args:
            audio: Path to audio file, or numpy array (float32)
            sample_rate: Sample rate if audio is numpy array
            **kwargs: Additional backend-specific parameters

        Returns:
            ASRResult with segments and timestamps
        """
        pass

    @property
    @abstractmethod
    def model_name(self) -> str:
        """Return the model name/identifier for this backend."""
        pass


class BackendNotFoundError(Exception):
    """Raised when no backend can handle the requested model."""
    pass
