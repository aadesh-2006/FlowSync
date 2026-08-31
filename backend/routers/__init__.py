"""Routers package.

Declares API endpoints and routes requests to appropriate controllers or services.
Business logic must reside in controllers/services, not directly in routers.
"""

from backend.routers.control import router as control_router
from backend.routers.health import router as health_router
from backend.routers.loop import router as loop_router
from backend.routers.simulation import router as simulation_router
from backend.routers.system import router as system_router

__all__ = [
    "health_router",
    "system_router",
    "simulation_router",
    "control_router",
    "loop_router",
]
