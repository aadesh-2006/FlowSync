from datetime import datetime, timezone
from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    """Response model for system health check."""

    status: str = Field(default="ok", description="Current service health status")
    service: str = Field(default="FlowSync Backend", description="Name of the service")
    version: str = Field(description="Current version of the application")
    environment: str = Field(description="Current operating environment")
    timestamp: datetime = Field(
        default_factory=lambda: datetime.now(timezone.utc),
        description="Timestamp of the health check in UTC",
    )
