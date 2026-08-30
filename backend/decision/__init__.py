"""Decision package for FlowSync.

Coordinates traffic context evaluation, vehicle priority scoring, fairness accounting,
bounded green allocation, safety validation, and safe fallback.
"""

from backend.decision.aggregator import SmootherConfig, TrafficContextSmoother
from backend.decision.allocator import AllocatorConfig, allocate_green_times
from backend.decision.engine import DecisionEngine, DecisionEngineConfig
from backend.decision.fairness import (
    FairnessConfig,
    compute_all_effective_priorities,
    compute_effective_priority,
)
from backend.decision.fallback import FallbackConfig, create_safe_fallback_decision
from backend.decision.scoring import (
    VehicleWeights,
    compute_all_base_scores,
    compute_traffic_score,
)
from backend.decision.validator import SafetyRulesConfig, SafetyValidator

__all__ = [
    "DecisionEngine",
    "DecisionEngineConfig",
    "VehicleWeights",
    "compute_traffic_score",
    "compute_all_base_scores",
    "FairnessConfig",
    "compute_effective_priority",
    "compute_all_effective_priorities",
    "AllocatorConfig",
    "allocate_green_times",
    "SafetyRulesConfig",
    "SafetyValidator",
    "FallbackConfig",
    "create_safe_fallback_decision",
    "SmootherConfig",
    "TrafficContextSmoother",
]
