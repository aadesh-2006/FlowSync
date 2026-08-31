"""Simulation control and observation router."""

from __future__ import annotations

import asyncio
from fastapi import APIRouter, Depends, HTTPException, Request
from backend.models.api import SimulationStatusResponse, StartSimulationRequest
from backend.services.flowsync_service import FlowSyncService

router = APIRouter(prefix="/api/v1/simulation", tags=["Simulation"])


def get_service(request: Request) -> FlowSyncService:
    return request.app.state.flowsync_service


@router.get(
    "/status",
    response_model=SimulationStatusResponse,
    summary="Get SUMO simulation status and vehicle telemetry",
)
async def get_simulation_status(
    service: FlowSyncService = Depends(get_service),
) -> SimulationStatusResponse:
    """Returns whether SUMO is active, current simulation time, phase, and vehicle counts."""
    return await asyncio.to_thread(service.get_simulation_status)


@router.post(
    "/start",
    response_model=SimulationStatusResponse,
    summary="Start the SUMO traffic simulation process",
)
async def start_simulation(
    payload: StartSimulationRequest = StartSimulationRequest(),
    service: FlowSyncService = Depends(get_service),
) -> SimulationStatusResponse:
    """Initializes SUMO and establishes TraCI connection (reusing existing process if already running)."""
    try:
        await asyncio.to_thread(service.start_simulation, gui=payload.gui)
        return await asyncio.to_thread(service.get_simulation_status)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Failed to start simulation: {exc}") from exc


@router.post(
    "/stop",
    response_model=SimulationStatusResponse,
    summary="Stop the SUMO traffic simulation process",
)
async def stop_simulation(
    service: FlowSyncService = Depends(get_service),
) -> SimulationStatusResponse:
    """Terminates the SUMO process and closes TraCI cleanly."""
    try:
        await asyncio.to_thread(service.stop_simulation)
        return await asyncio.to_thread(service.get_simulation_status)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Failed to stop simulation: {exc}") from exc
