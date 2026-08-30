"""Central Decision Engine coordinating traffic context evaluation,

fairness accounting, green allocation, and safety validation.
"""

from __future__ import annotations

import logging
from datetime import datetime, timezone
from typing import Dict, Optional
from pydantic import BaseModel, Field

from backend.decision.aggregator import SmootherConfig, TrafficContextSmoother
from backend.decision.allocator import AllocatorConfig, allocate_green_times
from backend.decision.fairness import FairnessConfig, compute_all_effective_priorities
from backend.decision.fallback import FallbackConfig, create_safe_fallback_decision
from backend.decision.scoring import VehicleWeights, compute_all_base_scores
from backend.decision.validator import SafetyRulesConfig, SafetyValidator
from backend.models.decision import (
    ApproachId,
    IntersectionTrafficContext,
    SignalDecision,
)

logger = logging.getLogger(__name__)


class DecisionEngineConfig(BaseModel):
    """Unified configuration for all Decision Engine subcomponents."""

    weights: VehicleWeights = Field(default_factory=VehicleWeights)
    fairness: FairnessConfig = Field(default_factory=FairnessConfig)
    allocator: AllocatorConfig = Field(default_factory=AllocatorConfig)
    safety: SafetyRulesConfig = Field(default_factory=SafetyRulesConfig)
    fallback: FallbackConfig = Field(default_factory=FallbackConfig)
    enable_smoothing: bool = Field(default=True, description="Enable temporal rolling-average smoothing")
    smoothing_window: int = Field(default=5, ge=1, description="Window size for context smoothing")


class DecisionEngine:
    """Coordinates traffic context evaluation to produce validated signal decisions.

    Architecture pipeline:
    TrafficContext
          ↓
    Degradation Check (Fallback if sensor degraded)
          ↓
    Temporal Context Smoother (Dampen single-frame spikes)
          ↓
    Vehicle Priority Scoring (Configurable PCU weights)
          ↓
    Fairness & Starvation Evaluator (240s service constraint)
          ↓
    Green Time Allocator (Min/max bounds & proportional allocation)
          ↓
    Safety Validator (Independent verification)
          ↓
    Validated SignalDecision
    """

    def __init__(self, config: DecisionEngineConfig | None = None) -> None:
        self.config = config or DecisionEngineConfig()
        self.smoother = TrafficContextSmoother(
            config=SmootherConfig(window_size=self.config.smoothing_window)
        )
        self.validator = SafetyValidator(config=self.config.safety)

    def reset_history(self) -> None:
        """Reset temporal smoothing history."""
        self.smoother.reset()

    def decide(self, context: IntersectionTrafficContext) -> SignalDecision:
        """Evaluate intersection traffic context and generate a validated signal decision.

        Args:
            context: Current traffic state for all approaches.

        Returns:
            Validated SignalDecision contract ready for downstream execution.
        """
        # Step 1: Check for degraded perception data
        if self._is_perception_degraded(context):
            logger.warning("Degraded perception detected. Generating safe fixed fallback.")
            fallback_decision = create_safe_fallback_decision(
                context=context,
                reason="Perception data is degraded or confidence is below reliable threshold",
                config=self.config.fallback,
            )
            return self.validator.apply_validation(fallback_decision, context)

        # Step 2: Apply temporal smoothing to prevent raw frame jitter
        effective_context = (
            self.smoother.smooth(context) if self.config.enable_smoothing else context
        )

        # Step 3: Check for emergency vehicles across approaches
        emergency_approach: Optional[ApproachId] = None
        for app_id, app_ctx in effective_context.approaches.items():
            if app_ctx.has_emergency:
                emergency_approach = app_id
                break

        # Step 4: Calculate base weighted traffic density scores
        base_scores = compute_all_base_scores(
            approaches=effective_context.approaches,
            weights=self.config.weights,
        )

        # Step 5: Incorporate waiting time, starvation boosts, and emergency priority
        effective_priorities, starvation_flags = compute_all_effective_priorities(
            base_scores=base_scores,
            approaches=effective_context.approaches,
            config=self.config.fairness,
        )

        # Step 6: Select approach for next service
        if emergency_approach:
            selected_approach = emergency_approach
            strategy = "emergency_preemption"
            explanation = (
                f"Emergency vehicle detected on approach '{emergency_approach}'. "
                f"Preempting normal cycle with {self.config.safety.min_clearance_sec}s safe clearance."
            )
        else:
            # Pick highest effective priority (ties broken deterministically by key order)
            selected_approach = max(
                effective_priorities.keys(),
                key=lambda aid: (effective_priorities[aid], aid),
            )
            starved_approaches = [aid for aid, flag in starvation_flags.items() if flag]
            if starved_approaches:
                strategy = "starvation_mitigation"
                explanation = (
                    f"Prioritizing approach '{selected_approach}' due to starvation prevention "
                    f"(waiting interval >= {self.config.fairness.max_service_interval_sec}s)."
                )
            else:
                strategy = "adaptive_priority"
                explanation = (
                    f"Approach '{selected_approach}' selected with highest density priority "
                    f"({effective_priorities[selected_approach]:.1f})."
                )

        # Step 7: Allocate green time durations based on relative priority
        green_allocations = allocate_green_times(
            priorities=effective_priorities,
            config=self.config.allocator,
        )

        # Step 8: Build proposed SignalDecision
        proposal = SignalDecision(
            timestamp=datetime.now(timezone.utc),
            selected_approach=selected_approach,
            green_allocations=green_allocations,
            priority_scores=effective_priorities,
            is_emergency=emergency_approach is not None,
            emergency_approach=emergency_approach,
            clearance_sec=self.config.safety.min_clearance_sec,
            strategy=strategy,
            is_validated=False,
            validation_result=None,
            explanation=explanation,
        )

        # Step 9: Pass through the independent Safety Validator
        validated_decision = self.validator.apply_validation(proposal, effective_context)

        return validated_decision

    def _is_perception_degraded(self, context: IntersectionTrafficContext) -> bool:
        """Determine if input context should be rejected due to low data quality."""
        if context.is_degraded:
            return True

        if not context.approaches:
            return True

        for app_ctx in context.approaches.values():
            if app_ctx.is_degraded or app_ctx.confidence < 0.2:
                return True

        return False
