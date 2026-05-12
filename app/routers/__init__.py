from app.routers.transcription import router as transcription_router
from app.routers.models import router as models_router
from app.routers.health import router as health_router

__all__ = [
    "transcription_router",
    "models_router",
    "health_router",
]
