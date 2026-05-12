# Parakeet ASR Service

OpenAI-compatible Automatic Speech Recognition API using Parakeet-TDT with ROCm/MIGraphX acceleration and speaker diarization support.

## Features

- OpenAI-compatible transcription API (`/v1/audio/transcriptions`)
- Parakeet-TDT-0.6b-v3 model with int8 quantization
- ROCm GPU acceleration via onnxruntime-migraphx
- Speaker diarization via pyannote.audio 3.1
- Model listing endpoint (`/v1/models`)
- Health check endpoint (`/health`)
- Configurable ASR backends (parakeet or vLLM)

## Quick Start

```bash
# Copy and edit environment
cp .env.example .env

# Build and run with Docker Compose
docker compose up -d
```

## API Usage

```bash
curl -X POST http://localhost:8090/v1/audio/transcriptions \
  -F "file=@audio.mp3" \
  -F "model=parakeet-tdt-0.6b-v3" \
  -F "response_format=verbose_json"
```

## Environment Variables

| Variable | Default | Description |
|----------|---------|-------------|
| `HF_TOKEN` | - | Hugging Face token for diarization models |
| `DEFAULT_MODEL` | `parakeet-tdt-0.6b-v3` | Default ASR model |
| `MODEL_QUANTIZATION` | `int8` | Quantization mode |
| `ENABLE_DIARIZATION_DEFAULT` | `true` | Enable speaker diarization |
| `MAX_FILE_SIZE_MB` | `2000` | Max upload file size |
