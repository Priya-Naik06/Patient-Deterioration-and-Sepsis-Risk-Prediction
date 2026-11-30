"""
FastAPI application entry point for the AI Healthcare Early Warning System.

Startup sequence
----------------
1. Create database tables (if DB is reachable).
2. Load ML model artefacts via ModelLoader.

CORS is configured for Vite dev server (localhost:5173) and common local ports.
All unhandled errors are caught globally and returned as clean JSON.
"""
from __future__ import annotations

import logging
from datetime import datetime, timezone

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app.api.health import router as health_router
from app.api.model import router as model_router
from app.api.prediction import router as prediction_router
from app.config import settings
from app.ml.model_loader import model_loader

# ---------------------------------------------------------------------------
# Logging setup
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.DEBUG if settings.DEBUG else logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
    datefmt="%Y-%m-%dT%H:%M:%S",
)
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# FastAPI application
# ---------------------------------------------------------------------------
app = FastAPI(
    title="AI Healthcare Early Warning System API",
    version="1.0.0",
    description=(
        "Time-series LSTM model for early detection of patient deterioration "
        "and sepsis risk prediction."
    ),
    docs_url="/docs",
    redoc_url="/redoc",
    openapi_url="/openapi.json",
)

# ---------------------------------------------------------------------------
# CORS middleware
# ---------------------------------------------------------------------------
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.CORS_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ---------------------------------------------------------------------------
# Include routers
# ---------------------------------------------------------------------------
app.include_router(health_router)
app.include_router(prediction_router)
app.include_router(model_router)

# ---------------------------------------------------------------------------
# Startup event
# ---------------------------------------------------------------------------

@app.on_event("startup")
async def on_startup() -> None:
    """Initialise database schema and load ML artefacts at application start."""
    logger.info("=== AI Healthcare Early Warning System API starting up ===")

    # 1. Create database tables (best-effort)
    try:
        from app.database.connection import Base, engine  # noqa: PLC0415
        if engine is not None:
            Base.metadata.create_all(bind=engine)
            logger.info("Database tables verified / created.")
        else:
            logger.warning("Database engine is None; skipping table creation.")
    except Exception as exc:  # noqa: BLE001
        logger.warning("Could not create database tables: %s", exc)

    # 2. Load ML artefacts
    logger.info("Loading ML model artefacts …")
    model_loader.load_model()
    if model_loader.is_loaded:
        metadata = model_loader.get_metadata()
        logger.info(
            "Model ready: %s v%s",
            metadata.get("model_name", "unknown"),
            metadata.get("version", "unknown"),
        )
    else:
        logger.warning(
            "Model artefacts could not be loaded. "
            "Prediction endpoints will return HTTP 503 until artefacts are available."
        )

    logger.info("=== Startup complete ===")


# ---------------------------------------------------------------------------
# Shutdown event
# ---------------------------------------------------------------------------

@app.on_event("shutdown")
async def on_shutdown() -> None:
    """Clean up resources on graceful shutdown."""
    logger.info("=== AI Healthcare Early Warning System API shutting down ===")


# ---------------------------------------------------------------------------
# Global exception handlers
# ---------------------------------------------------------------------------

@app.exception_handler(404)
async def not_found_handler(request: Request, exc: Exception) -> JSONResponse:
    """Return a clean JSON 404 instead of FastAPI's default HTML response."""
    return JSONResponse(
        status_code=404,
        content={
            "error": "Not Found",
            "message": f"The requested resource '{request.url.path}' does not exist.",
            "timestamp": datetime.now(timezone.utc).isoformat(),
        },
    )


@app.exception_handler(500)
async def internal_error_handler(request: Request, exc: Exception) -> JSONResponse:
    """Catch-all for unhandled exceptions – never expose stack traces to the client."""
    logger.exception("Unhandled 500 error for %s %s", request.method, request.url.path)
    return JSONResponse(
        status_code=500,
        content={
            "error": "Internal Server Error",
            "message": "An unexpected error occurred. Please try again later.",
            "timestamp": datetime.now(timezone.utc).isoformat(),
        },
    )


# ---------------------------------------------------------------------------
# Root endpoint
# ---------------------------------------------------------------------------

@app.get("/", summary="API root – basic info", tags=["Root"])
async def root() -> dict:
    """Return basic API information and available endpoint groups."""
    return {
        "name": "AI Healthcare Early Warning System API",
        "version": "1.0.0",
        "status": "running",
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "endpoints": {
            "health": "/api/health",
            "predict_json": "/api/predict",
            "predict_csv": "/api/predict/csv",
            "model_info": "/api/model-info",
            "save_prediction": "/api/predictions",
            "get_prediction": "/api/predictions/{id}",
            "docs": "/docs",
            "redoc": "/redoc",
        },
    }
