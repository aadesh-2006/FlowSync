"""System health and operational status router."""

from __future__ import annotations

import asyncio
from fastapi import APIRouter, Depends, Request
from backend.models.api import SystemStatusResponse
from backend.services.flowsync_service import FlowSyncService

router = APIRouter(prefix="/api/v1", tags=["System"])


def get_service(request: Request) -> FlowSyncService:
    """Dependency provider for the application service container."""
    return request.app.state.flowsync_service


@router.get(
    "/status",
    response_model=SystemStatusResponse,
    summary="Get overall FlowSync system telemetry and status",
)
async def get_system_status(service: FlowSyncService = Depends(get_service)) -> SystemStatusResponse:
    """Returns high-level system state, recent decision metrics, and simulation activity."""
    return await asyncio.to_thread(service.get_system_status)
