"""
ASR Backend Factory
Creates and caches ASR backends based on configuration
"""

import logging
import threading
from typing import Dict, Optional, Type

from app.config import settings
from app.models.base_asr import BaseASRBackend, BackendNotFoundError
from app.models.asr_model import ParakeetASRBackend
from app.models.vllm_backend import VLLMASRBackend

logger = logging.getLogger(__name__)


_BACKEND_REGISTRY: Dict[str, Type[BaseASRBackend]] = {}
_BACKEND_CACHE: Dict[str, BaseASRBackend] = {}
_BACKEND_LOCK = threading.Lock()


def register_backend(name: str, backend_class: Type[BaseASRBackend]) -> None:
    """
    Register an ASR backend class.

    Args:
        name: Name of the backend (e.g., "parakeet", "vllm")
        backend_class: The backend class to register
    """
    _BACKEND_REGISTRY[name] = backend_class
    logger.info(f"Registered ASR backend: {name}")


def get_backend(name: Optional[str] = None, **kwargs) -> BaseASRBackend:
    """
    Get or create an ASR backend instance.

    Args:
        name: Backend name (uses settings.asr_backend if not specified)
        **kwargs: Additional backend-specific kwargs

    Returns:
        An initialized ASR backend

    Raises:
        BackendNotFoundError: If the requested backend is not registered
    """
    backend_name = name or settings.asr_backend
    cache_key = f"{backend_name}:{kwargs}"

    if cache_key in _BACKEND_CACHE:
        return _BACKEND_CACHE[cache_key]

    with _BACKEND_LOCK:
        if cache_key in _BACKEND_CACHE:
            return _BACKEND_CACHE[cache_key]

        if backend_name not in _BACKEND_REGISTRY:
            raise BackendNotFoundError(
                f"ASR backend '{backend_name}' not registered. "
                f"Available backends: {list(_BACKEND_REGISTRY.keys())}"
            )

        backend_class = _BACKEND_REGISTRY[backend_name]
        backend = backend_class(**kwargs)
        _BACKEND_CACHE[cache_key] = backend

        logger.info(f"Created ASR backend: {backend_name}")
        return backend


register_backend("parakeet", ParakeetASRBackend)
register_backend("vllm", VLLMASRBackend)
