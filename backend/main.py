"""Main application entry point for the FlowSync FastAPI service.

Handles application lifecycle, middleware, dependency injection, and router registration.
Business logic, TraCI commands, and ML inference are strictly delegated to services.
"""

import sys
from contextlib import asynccontextmanager
from pathlib import Path

# Ensure project root is on sys.path for direct script execution
project_root = Path(__file__).resolve().parent.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from backend.config.settings import settings
from backend.routers.control import router as control_router
from backend.routers.health import router as health_router
from backend.routers.loop import router as loop_router
from backend.routers.simulation import router as simulation_router
from backend.routers.system import router as system_router
from backend.services.flowsync_service import FlowSyncService


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Manage application lifecycle and long-lived system resources.

    Ensures clean shutdown and release of the SUMO TraCI simulation on shutdown.
    """
    # Startup: Ensure service container is initialized
    if not hasattr(app.state, "flowsync_service") or app.state.flowsync_service is None:
        app.state.flowsync_service = FlowSyncService()
    yield
    # Shutdown: Cleanly release SUMO/TraCI resources
    if hasattr(app.state, "flowsync_service") and app.state.flowsync_service:
        app.state.flowsync_service.shutdown()


def create_app() -> FastAPI:
    """Application factory for the FlowSync FastAPI service."""
    app = FastAPI(
        title=settings.PROJECT_NAME,
        version=settings.VERSION,
        description="FlowSync - Simulated Adaptive Traffic Signal Control System",
        docs_url="/docs",
        redoc_url="/redoc",
        lifespan=lifespan,
    )

    # Initialize long-lived application orchestrator
    app.state.flowsync_service = FlowSyncService()

    # Configure CORS for future frontend dashboard communication
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.CORS_ORIGINS,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # Register API routers
    app.include_router(health_router, prefix=settings.API_V1_STR)
    app.include_router(health_router)  # Also expose /health at root level
    app.include_router(system_router)
    app.include_router(simulation_router)
    app.include_router(control_router)
    app.include_router(loop_router)

    @app.get("/", tags=["Root"])
    async def root():
        return {
            "name": settings.PROJECT_NAME,
            "version": settings.VERSION,
            "status": "online",
            "docs_url": "/docs",
            "health_url": f"{settings.API_V1_STR}/health",
            "system_status_url": "/api/v1/status",
        }

    return app


app = create_app()

if __name__ == "__main__":
    import uvicorn

    uvicorn.run("backend.main:app", host="127.0.0.1", port=8000, reload=True)
