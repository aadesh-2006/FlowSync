"""Traffic control cycle execution router."""

from __future__ import annotations

import asyncio
from fastapi import APIRouter, Depends, HTTPException, Request
from backend.models.api import RunCycleRequest, RunCycleResponse, SystemStatusResponse
from backend.services.flowsync_service import FlowSyncService

router = APIRouter(prefix="/api/v1/control", tags=["Control"])


def get_service(request: Request) -> FlowSyncService:
    return request.app.state.flowsync_service


@router.post(
    "/run-cycle",
    response_model=RunCycleResponse,
    summary="Execute one or more end-to-end traffic control cycles",
)
async def run_control_cycle(
    payload: RunCycleRequest = RunCycleRequest(),
    service: FlowSyncService = Depends(get_service),
) -> RunCycleResponse:
    """Executes the full chain:

    Perception -> Context -> Decision -> Safety Validation -> SUMO Actuation.
    """
    try:
        return await asyncio.to_thread(
            service.run_multiple_cycles,
            count=payload.cycles,
            advance_steps=payload.advance_steps,
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Cycle execution error: {exc}") from exc


@router.post(
    "/reset",
    response_model=SystemStatusResponse,
    summary="Reset control cycle counters and decision history",
)
async def reset_control_state(
    service: FlowSyncService = Depends(get_service),
) -> SystemStatusResponse:
    """Resets waiting times, total cycles, and history back to initial state."""
    await asyncio.to_thread(service.reset_state)
    return await asyncio.to_thread(service.get_system_status)
