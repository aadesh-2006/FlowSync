"""Continuous control loop API router."""

from __future__ import annotations

import asyncio
from typing import List
from fastapi import APIRouter, Depends, HTTPException, Request

from backend.models.loop import (
    LoopStatusResponse,
    RunStepsRequest,
    StartLoopRequest,
    StepResult,
)
from backend.services.flowsync_service import FlowSyncService

router = APIRouter(prefix="/api/v1/loop", tags=["Continuous Loop"])


def get_service(request: Request) -> FlowSyncService:
    return request.app.state.flowsync_service


@router.get(
    "/status",
    response_model=LoopStatusResponse,
    summary="Get continuous control loop status and phase telemetry",
)
async def get_loop_status(
    service: FlowSyncService = Depends(get_service),
) -> LoopStatusResponse:
    """Returns current loop running state, active approach, remaining green time, and step metrics."""
    return await asyncio.to_thread(service.get_loop_status)


@router.post(
    "/start",
    response_model=LoopStatusResponse,
    summary="Start the continuous perception-to-control loop in background",
)
async def start_loop(
    payload: StartLoopRequest = StartLoopRequest(),
    service: FlowSyncService = Depends(get_service),
) -> LoopStatusResponse:
    """Launches the continuous control loop in a managed background thread."""
    try:
        await asyncio.to_thread(
            service.start_continuous_loop,
            decision_interval_sec=payload.decision_interval_sec,
            min_hold_time_sec=payload.min_hold_time_sec,
            step_delay_sec=payload.step_delay_sec,
            gui=payload.gui,
        )
        return await asyncio.to_thread(service.get_loop_status)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Failed to start loop: {exc}") from exc


@router.post(
    "/stop",
    response_model=LoopStatusResponse,
    summary="Stop the continuous background control loop",
)
async def stop_loop(
    service: FlowSyncService = Depends(get_service),
) -> LoopStatusResponse:
    """Stops the continuous control loop cleanly without terminating the simulation."""
    try:
        await asyncio.to_thread(service.stop_continuous_loop)
        return await asyncio.to_thread(service.get_loop_status)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Failed to stop loop: {exc}") from exc


@router.post(
    "/step",
    response_model=List[StepResult],
    summary="Execute N discrete deterministic steps in the control loop",
)
async def step_loop(
    payload: RunStepsRequest = RunStepsRequest(),
    service: FlowSyncService = Depends(get_service),
) -> List[StepResult]:
    """Advances the control loop by N deterministic simulation steps."""
    try:
        return await asyncio.to_thread(service.step_continuous_loop, steps=payload.steps)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Step execution failed: {exc}") from exc
