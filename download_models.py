#!/usr/bin/env python3
"""
Pre-download models for Parakeet ASR Service.
Downloads:
- Parakeet-TDT-0.6b-v3 ONNX model
- Silero VAD model
- Pyannote models (if HF_TOKEN is available)
"""

import os
import sys
import logging
from pathlib import Path

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)

# Set HF cache directory
MODELS_DIR = Path.home() / "models"
ONNX_DIR = MODELS_DIR / "onnx"
HF_HOME = str(MODELS_DIR)
HF_HUB_CACHE = str(MODELS_DIR)

os.environ["HF_HOME"] = HF_HOME
os.environ["HF_HUB_CACHE"] = HF_HUB_CACHE
os.environ["TRANSFORMERS_CACHE"] = MODELS_DIR / "transformers"

# Get HF token from environment or .env
HF_TOKEN = os.environ.get("HF_TOKEN", "")
if not HF_TOKEN:
    # Try to load from .env file
    env_path = Path(__file__).parent.parent / ".env"
    if env_path.exists():
        with open(env_path, "r") as f:
            for line in f:
                line = line.strip()
                if line and not line.startswith("#") and "=" in line:
                    key, value = line.split("=", 1)
                    if key.strip().upper() == "HF_TOKEN":
                        HF_TOKEN = value.strip()
                        os.environ["HF_TOKEN"] = HF_TOKEN
                        break


def download_parakeet():
    """Download Parakeet-TDT-0.6b-v3 ONNX model via onnx-asr."""
    logger.info("=" * 60)
    logger.info("Downloading Parakeet-TDT-0.6b-v3 ONNX model")
    logger.info("=" * 60)

    try:
        import onnx_asr

        logger.info("Loading Parakeet model (will download if not cached)...")
        model = onnx_asr.load_model(
            "nemo-parakeet-tdt-0.6b-v3",
            quantization="int8",
        )

        # Also load with timestamps and VAD
        model = model.with_timestamps()
        logger.info("Model loaded with timestamps enabled")

        # Load VAD
        vad = onnx_asr.load_vad("silero")
        model = model.with_vad(vad)
        logger.info("Model loaded with Silero VAD enabled")

        logger.info("✅ Parakeet model downloaded and cached successfully")
        return True

    except Exception as e:
        logger.error(f"❌ Failed to download Parakeet model: {e}")
        import traceback
        traceback.print_exc()
        return False


def download_pyannote():
    """Download Pyannote diarization models if HF_TOKEN is available."""
    if not HF_TOKEN:
        logger.warning("=" * 60)
        logger.warning("HF_TOKEN not set - skipping pyannote model download")
        logger.warning("Diarization will not work until HF_TOKEN is configured.")
        logger.warning("=" * 60)
        return False

    logger.info("=" * 60)
    logger.info("Downloading Pyannote diarization models")
    logger.info("=" * 60)

    try:
        import torch
        from pyannote.audio import Pipeline

        # Check for CUDA/ROCm
        device = "cuda" if torch.cuda.is_available() else "cpu"
        logger.info(f"Using device: {device}")

        # Download and cache the pipeline
        logger.info(f"Loading pyannote/speaker-diarization-3.1...")
        pipeline = Pipeline.from_pretrained(
            "pyannote/speaker-diarization-3.1",
            use_auth_token=HF_TOKEN,
        )
        pipeline.to(torch.device(device))

        # Run a quick test to cache all sub-models
        logger.info("Testing pipeline (this will download all sub-models)...")
        try:
            # Create a short silence for testing
            # Use soundfile instead of torchaudio to avoid torchcodec dependency
            import tempfile
            import numpy as np
            import soundfile as sf

            silence = np.zeros((16000, 1), dtype=np.float32)  # 1 second of silence
            sample_rate = 16000
            
            with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as f:
                sf.write(f.name, silence, sample_rate)
                temp_path = f.name
            
            try:
                # Load audio with soundfile and pass as dict to avoid torchcodec
                data, sr = sf.read(temp_path, dtype='float32')
                if len(data.shape) == 1:
                    waveform = torch.from_numpy(data).unsqueeze(0)
                else:
                    waveform = torch.from_numpy(data).t()
                
                # Run diarization with pre-loaded audio dict (bypasses torchcodec)
                pipeline({"waveform": waveform, "sample_rate": sr})
            finally:
                os.unlink(temp_path)

            logger.info("✅ Pyannote models downloaded and cached successfully")
        except Exception as test_error:
            logger.warning(f"Test failed (models may still have been downloaded): {test_error}")
            logger.info("✅ Pyannote model files downloaded (test skipped)")

        return True

    except Exception as e:
        logger.error(f"❌ Failed to download pyannote models: {e}")
        import traceback
        traceback.print_exc()
        return False


def verify_dependencies():
    """Verify all required packages are installed."""
    logger.info("=" * 60)
    logger.info("Verifying dependencies")
    logger.info("=" * 60)

    all_ok = True

    # Check onnx-asr
    try:
        import onnx_asr
        logger.info(f"✅ onnx-asr: {onnx_asr.__version__ if hasattr(onnx_asr, '__version__') else 'available'}")
    except ImportError as e:
        logger.error(f"❌ onnx-asr not installed: {e}")
        all_ok = False

    # Check onnxruntime
    try:
        import onnxruntime as ort
        logger.info(f"✅ onnxruntime: {ort.__version__}")
        logger.info(f"   Available providers: {ort.get_available_providers()}")
    except ImportError as e:
        logger.error(f"❌ onnxruntime not installed: {e}")
        all_ok = False

    # Check pyannote
    try:
        import pyannote.audio
        logger.info(f"✅ pyannote.audio: available")
    except ImportError as e:
        logger.warning(f"⚠️ pyannote.audio not installed (diarization won't work): {e}")

    # Check torch
    try:
        import torch
        logger.info(f"✅ torch: {torch.__version__}")
        if torch.cuda.is_available():
            logger.info(f"   CUDA/ROCm available: {torch.cuda.get_device_name(0)}")
        else:
            logger.warning(f"   CUDA/ROCm NOT available - will use CPU")
    except ImportError as e:
        logger.error(f"❌ torch not installed: {e}")
        all_ok = False

    return all_ok


def main():
    """Main entry point."""
    logger.info("=" * 60)
    logger.info("Parakeet ASR Service - Model Pre-Download")
    logger.info("=" * 60)

    # Create directories
    ONNX_DIR.mkdir(parents=True, exist_ok=True)
    logger.info(f"Model cache directory: {HF_HOME}")

    # Verify dependencies first
    if not verify_dependencies():
        logger.warning("Some dependencies are missing.")
        logger.warning("Install with: pip install -r requirements.txt")
        logger.warning("Install onnxruntime-migraphx from AMD repo.")
        # Continue anyway - user may want to install later

    # Download Parakeet
    parakeet_ok = download_parakeet()

    # Download pyannote (if token is available)
    pyannote_ok = download_pyannote()

    logger.info("=" * 60)
    logger.info("Summary")
    logger.info("=" * 60)

    if parakeet_ok:
        logger.info("✅ Parakeet model: READY")
    else:
        logger.info("❌ Parakeet model: FAILED")

    if HF_TOKEN:
        if pyannote_ok:
            logger.info("✅ Pyannote diarization: READY")
        else:
            logger.info("❌ Pyannote diarization: FAILED")
    else:
        logger.info("⚠️ Pyannote diarization: HF_TOKEN not set")

    logger.info("=" * 60)
    logger.info("Next steps:")
    logger.info("1. Build the Docker image:")
    logger.info("   cd /home/nirve/docker/llama-docker-compose/parakeet-asr-service")
    logger.info("   docker compose build")
    logger.info("")
    logger.info("2. Start the service:")
    logger.info("   docker compose up -d")
    logger.info("")
    logger.info("3. Test the API:")
    logger.info("   curl http://localhost:8090/health")
    logger.info("=" * 60)

    return 0 if parakeet_ok else 1


if __name__ == "__main__":
    sys.exit(main())
