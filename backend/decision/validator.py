"""Safety validation layer for proposed traffic signal decisions.

Ensures that no proposed signal timing violates physical constraints, legal bounds,
or safety requirements before being forwarded to simulation actuators.
"""

from __future__ import annotations

import math
from typing import List, Optional
from pydantic import BaseModel, Field

from backend.models.decision import (
    ApproachId,
    IntersectionTrafficContext,
    SignalDecision,
    VALID_APPROACHES,
    ValidationResult,
)


class SafetyRulesConfig(BaseModel):
    """Configurable boundaries and safety constraints."""

    min_green_sec: float = Field(default=15.0, gt=0.0, description="Absolute lower bound on green duration")
    max_green_sec: float = Field(default=60.0, gt=0.0, description="Absolute upper bound on green duration")
    max_cycle_budget_sec: float = Field(default=240.0, gt=0.0, description="Maximum allowable total cycle allocation")
    max_allowed_wait_sec: float = Field(default=240.0, gt=0.0, description="Maximum permitted waiting time before service")
    min_clearance_sec: float = Field(default=2.0, gt=0.0, description="Minimum clearance duration before signal switch")


class SafetyValidator:
    """Independent validator that verifies proposed signal timing decisions."""

    def __init__(self, config: SafetyRulesConfig | None = None) -> None:
        self.config = config or SafetyRulesConfig()

    def validate(
        self,
        decision: SignalDecision,
        context: Optional[IntersectionTrafficContext] = None,
    ) -> ValidationResult:
        """Validate a proposed signal decision against all configured safety rules.

        Args:
            decision: Proposed SignalDecision to inspect.
            context: Optional traffic context to cross-reference waiting times and sensor flags.

        Returns:
            ValidationResult with is_valid=True if all checks pass, or details of violations.
        """
        violations: List[str] = []

        # 1. Validate approach IDs
        if decision.selected_approach not in VALID_APPROACHES:
            violations.append(f"Invalid selected approach: '{decision.selected_approach}'")

        for app_id in decision.green_allocations.keys():
            if app_id not in VALID_APPROACHES:
                violations.append(f"Invalid approach ID in allocations: '{app_id}'")

        # 2. Validate timing bounds (min_green and max_green)
        for app_id, duration in decision.green_allocations.items():
            if math.isnan(duration) or math.isinf(duration) or duration <= 0:
                violations.append(f"Approach '{app_id}' has non-finite or non-positive duration: {duration}")
                continue

            if duration < self.config.min_green_sec:
                violations.append(
                    f"Approach '{app_id}' green duration {duration:.1f}s violates minimum bound {self.config.min_green_sec:.1f}s"
                )

            if duration > self.config.max_green_sec:
                violations.append(
                    f"Approach '{app_id}' green duration {duration:.1f}s violates maximum bound {self.config.max_green_sec:.1f}s"
                )

        # 3. Validate total cycle budget (240s constraint)
        total_green = sum(decision.green_allocations.values())
        if total_green > self.config.max_cycle_budget_sec:
            violations.append(
                f"Total allocated green time {total_green:.1f}s exceeds maximum cycle budget {self.config.max_cycle_budget_sec:.1f}s"
            )

        # 4. Validate clearance interval
        if decision.clearance_sec < self.config.min_clearance_sec:
            violations.append(
                f"Clearance interval {decision.clearance_sec:.1f}s is below safety minimum {self.config.min_clearance_sec:.1f}s"
            )

        # 5. Validate starvation constraint against context (if context is supplied)
        if context and context.approaches:
            for app_id, app_ctx in context.approaches.items():
                if app_ctx.waiting_time_sec >= self.config.max_allowed_wait_sec:
                    # The starved approach must either be selected or receive active allocation
                    alloc = decision.green_allocations.get(app_id, 0.0)
                    if decision.selected_approach != app_id and alloc < self.config.min_green_sec:
                        violations.append(
                            f"Approach '{app_id}' has waited {app_ctx.waiting_time_sec:.1f}s (>= {self.config.max_allowed_wait_sec:.1f}s) "
                            f"but was not prioritized for service (starvation violation)"
                        )

        # 6. Validate emergency handling
        if decision.is_emergency:
            if not decision.emergency_approach:
                violations.append("Decision marked as emergency preemption but no emergency approach specified")
            elif decision.selected_approach != decision.emergency_approach:
                violations.append(
                    f"Emergency on '{decision.emergency_approach}' but selected approach is '{decision.selected_approach}'"
                )

        is_valid = len(violations) == 0
        reason = "All safety rules passed" if is_valid else "; ".join(violations)

        return ValidationResult(
            is_valid=is_valid,
            violations=violations,
            reason=reason,
        )

    def apply_validation(
        self,
        decision: SignalDecision,
        context: Optional[IntersectionTrafficContext] = None,
    ) -> SignalDecision:
        """Validate and attach the safety validation result to the decision."""
        result = self.validate(decision, context)
        decision.is_validated = result.is_valid
        decision.validation_result = result
        return decision
