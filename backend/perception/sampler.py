"""Configurable frame sampling for the perception pipeline."""

from __future__ import annotations

import logging
from typing import Optional

logger = logging.getLogger(__name__)


class FrameSampler:
    """Controls which incoming video frames are forwarded to the YOLO detector.

    Avoids processing redundant frames at full camera framerate (e.g. 60 or 120 FPS),
    optimizing inference efficiency for CPU execution.
    """

    def __init__(
        self,
        source_fps: float = 30.0,
        target_fps: float = 10.0,
        sample_interval: Optional[int] = None,
    ) -> None:
        """Initialize the frame sampler.

        Args:
            source_fps: Framerate of the input camera or video feed.
            target_fps: Desired perception processing frequency in FPS.
            sample_interval: Explicit frame step override. If provided, overrides target_fps.
        """
        self.source_fps = max(1.0, float(source_fps))
        self.target_fps = max(0.1, min(self.source_fps, float(target_fps)))

        if sample_interval is not None and sample_interval >= 1:
            self._interval = sample_interval
        else:
            self._interval = max(1, int(round(self.source_fps / self.target_fps)))

        logger.info(
            "FrameSampler initialized: source_fps=%.1f, target_fps=%.1f -> sampling every %d frame(s)",
            self.source_fps,
            self.target_fps,
            self._interval,
        )

    @property
    def sample_interval(self) -> int:
        """Number of source frames between processed samples."""
        return self._interval

    def should_sample(self, frame_index: int) -> bool:
        """Determine if the given frame index should be processed.

        Args:
            frame_index: 0-indexed frame sequence number.

        Returns:
            True if this frame should be passed to the detector, False to skip.
        """
        return (frame_index % self._interval) == 0

    def update_sampling(self, target_fps: float) -> None:
        """Dynamically adjust the target processing FPS at runtime."""
        self.target_fps = max(0.1, min(self.source_fps, float(target_fps)))
        self._interval = max(1, int(round(self.source_fps / self.target_fps)))
        logger.info("Sampling updated: new target_fps=%.1f (interval=%d)", self.target_fps, self._interval)
