"""Comprehensive automated tests for the FlowSync Decision Engine."""

import unittest
from datetime import datetime, timezone

from backend.decision.aggregator import SmootherConfig, TrafficContextSmoother
from backend.decision.allocator import AllocatorConfig, allocate_green_times
from backend.decision.engine import DecisionEngine, DecisionEngineConfig
from backend.decision.fairness import FairnessConfig, compute_effective_priority
from backend.decision.scoring import VehicleWeights, compute_traffic_score
from backend.decision.validator import SafetyRulesConfig, SafetyValidator
from backend.models.decision import (
    ApproachId,
    ApproachTrafficContext,
    IntersectionTrafficContext,
    SignalDecision,
    VehicleCounts,
)


class TestDecisionEngine(unittest.TestCase):
    """Unit and behavioral tests for the decision engine, allocator, and validator."""

    def setUp(self):
        self.engine = DecisionEngine()

    def _make_context(
        self,
        north: int = 0,
        south: int = 0,
        east: int = 0,
        west: int = 0,
        waiting_times: dict[ApproachId, float] | None = None,
        emergencies: dict[ApproachId, bool] | None = None,
        degraded: bool = False,
    ) -> IntersectionTrafficContext:
        """Helper to construct an IntersectionTrafficContext with passenger cars by default."""
        waits = waiting_times or {"north": 0.0, "south": 0.0, "east": 0.0, "west": 0.0}
        emg = emergencies or {"north": False, "south": False, "east": False, "west": False}
        counts = {
            "north": VehicleCounts(car=north),
            "south": VehicleCounts(car=south),
            "east": VehicleCounts(car=east),
            "west": VehicleCounts(car=west),
        }
        approaches = {
            app_id: ApproachTrafficContext(
                approach_id=app_id,
                counts=counts[app_id],
                waiting_time_sec=waits.get(app_id, 0.0),
                has_emergency=emg.get(app_id, False),
                confidence=1.0 if not degraded else 0.1,
                is_degraded=degraded,
            )
            for app_id in ["north", "south", "east", "west"]
        }
        return IntersectionTrafficContext(
            timestamp=datetime.now(timezone.utc),
            approaches=approaches,
            is_degraded=degraded,
        )

    def test_01_higher_traffic_produces_higher_priority(self):
        """Test 1: Approaches with more traffic receive higher priority scores."""
        ctx = self._make_context(north=50, south=20, east=10, west=0)
        decision = self.engine.decide(ctx)

        self.assertGreater(decision.priority_scores["north"], decision.priority_scores["south"])
        self.assertGreater(decision.priority_scores["south"], decision.priority_scores["east"])
        self.assertGreater(decision.priority_scores["east"], decision.priority_scores["west"])
        self.assertEqual(decision.selected_approach, "north")

    def test_02_vehicle_weights_applied_correctly(self):
        """Test 2: Heavier vehicle types contribute more to the priority score according to weights."""
        weights = VehicleWeights(car=1.0, motorcycle=0.5, bus=2.5, truck=2.5)

        car_score = compute_traffic_score(VehicleCounts(car=10), weights)
        bike_score = compute_traffic_score(VehicleCounts(motorcycle=10), weights)
        bus_score = compute_traffic_score(VehicleCounts(bus=10), weights)
        truck_score = compute_traffic_score(VehicleCounts(truck=10), weights)

        self.assertEqual(car_score, 10.0)
        self.assertEqual(bike_score, 5.0)
        self.assertEqual(bus_score, 25.0)
        self.assertEqual(truck_score, 25.0)

        # 2 buses (2 * 2.5 = 5.0) equal 5 cars (5 * 1.0 = 5.0)
        self.assertEqual(
            compute_traffic_score(VehicleCounts(bus=2), weights),
            compute_traffic_score(VehicleCounts(car=5), weights),
        )

    def test_03_maximum_green_is_respected(self):
        """Test 3: An extremely high traffic approach is clamped to max_green_sec."""
        config = AllocatorConfig(min_green_sec=15.0, max_green_sec=60.0)
        # North has massive volume
        priorities = {"north": 1000.0, "south": 100.0, "east": 50.0, "west": 10.0}
        allocations = allocate_green_times(priorities, config)

        self.assertEqual(allocations["north"], 60.0)
        for app_id, duration in allocations.items():
            self.assertLessEqual(duration, 60.0, f"{app_id} exceeded max green")

    def test_04_minimum_green_is_respected(self):
        """Test 4: Approaches with zero or very low traffic still receive min_green_sec."""
        config = AllocatorConfig(min_green_sec=15.0, max_green_sec=60.0)
        priorities = {"north": 100.0, "south": 0.0, "east": 1.0, "west": 0.0}
        allocations = allocate_green_times(priorities, config)

        self.assertEqual(allocations["south"], 15.0)
        self.assertEqual(allocations["west"], 15.0)
        self.assertEqual(allocations["east"], 15.0)

    def test_05_low_priority_approach_cannot_starve_indefinitely(self):
        """Test 5: Waiting time accumulates to boost low-density approaches over high-density approaches."""
        # West has only 2 cars, but has waited 150 seconds.
        # North has 30 cars, but just received green (waiting = 0 seconds).
        ctx = self._make_context(
            north=30,
            south=10,
            east=5,
            west=2,
            waiting_times={"north": 0.0, "south": 10.0, "east": 10.0, "west": 150.0},
        )
        decision = self.engine.decide(ctx)

        # West: 2.0 (base) + (150 * 0.25) = 39.5
        # North: 30.0 (base) + (0 * 0.25) = 30.0
        # West should surpass North because of accumulated waiting time
        self.assertGreater(decision.priority_scores["west"], decision.priority_scores["north"])
        self.assertEqual(decision.selected_approach, "west")

    def test_06_maximum_waiting_service_constraint_respected(self):
        """Test 6: When an approach reaches the 240-second service constraint, it is guaranteed service."""
        # East has 0 cars, but has been waiting 240 seconds!
        ctx = self._make_context(
            north=50,
            south=40,
            east=0,
            west=30,
            waiting_times={"north": 10.0, "south": 10.0, "east": 240.0, "west": 10.0},
        )
        decision = self.engine.decide(ctx)

        self.assertEqual(decision.selected_approach, "east")
        self.assertEqual(decision.strategy, "starvation_mitigation")
        self.assertTrue(decision.is_validated)

    def test_07_emergency_vehicle_increases_priority(self):
        """Test 7: Emergency vehicle detection preempts normal density scheduling."""
        # South has an ambulance, even though North has 10x more vehicles
        ctx = self._make_context(
            north=80,
            south=5,
            east=10,
            west=10,
            emergencies={"north": False, "south": True, "east": False, "west": False},
        )
        decision = self.engine.decide(ctx)

        self.assertTrue(decision.is_emergency)
        self.assertEqual(decision.selected_approach, "south")
        self.assertEqual(decision.emergency_approach, "south")
        self.assertEqual(decision.strategy, "emergency_preemption")
        self.assertGreaterEqual(decision.clearance_sec, 2.0, "Clearance interval required before switch")

    def test_08_one_frame_traffic_spike_damped_by_smoother(self):
        """Test 8: Context smoothing prevents rapid timing jitter from a single outlier frame."""
        smoother = TrafficContextSmoother(config=SmootherConfig(window_size=5))

        # 4 consecutive frames with ~10 cars
        for _ in range(4):
            c = self._make_context(north=10, south=10, east=10, west=10)
            smoothed = smoother.smooth(c)

        # 5th frame has a sudden anomalous spike of 100 cars
        spike_context = self._make_context(north=100, south=10, east=10, west=10)
        smoothed = smoother.smooth(spike_context)

        # Smoothed count should be (10+10+10+10+100)/5 = 28 cars, NOT 100
        self.assertEqual(smoothed.approaches["north"].counts.car, 28)
        self.assertLess(smoothed.approaches["north"].counts.car, 50)

    def test_09_safety_validator_rejects_invalid_decisions(self):
        """Test 9: Safety validator catches and rejects rule violations."""
        validator = SafetyValidator(config=SafetyRulesConfig(min_green_sec=15.0, max_green_sec=60.0))

        # Violation A: Negative or sub-minimum duration (e.g. 5s)
        invalid_decision = SignalDecision(
            selected_approach="north",
            green_allocations={"north": 5.0, "south": 30.0, "east": 30.0, "west": 30.0},
            priority_scores={"north": 10.0, "south": 10.0, "east": 10.0, "west": 10.0},
        )
        result = validator.validate(invalid_decision)
        self.assertFalse(result.is_valid)
        self.assertTrue(any("violates minimum bound" in v for v in result.violations))

        # Violation B: Exceeds max green (e.g. 90s)
        invalid_decision.green_allocations["north"] = 90.0
        result = validator.validate(invalid_decision)
        self.assertFalse(result.is_valid)
        self.assertTrue(any("violates maximum bound" in v for v in result.violations))

        # Violation C: Total cycle exceeds 240s
        invalid_decision.green_allocations = {"north": 60.0, "south": 60.0, "east": 60.0, "west": 65.0}
        result = validator.validate(invalid_decision)
        self.assertFalse(result.is_valid)
        self.assertTrue(any("exceeds maximum cycle budget" in v for v in result.violations))

    def test_10_degraded_perception_activates_safe_fallback(self):
        """Test 10: Unreliable sensor data causes safe fallback rather than aggressive adaptive decisions."""
        degraded_context = self._make_context(north=95, south=80, east=15, west=10, degraded=True)
        decision = self.engine.decide(degraded_context)

        self.assertEqual(decision.strategy, "safe_fixed_fallback")
        self.assertTrue(decision.is_validated)
        self.assertIn("SAFE FALLBACK", decision.explanation)
        # Allocates conservative equal timing (30.0s) rather than proportional to the unverified counts
        self.assertEqual(decision.green_allocations["north"], 30.0)
        self.assertEqual(decision.green_allocations["south"], 30.0)
        self.assertEqual(decision.green_allocations["east"], 30.0)
        self.assertEqual(decision.green_allocations["west"], 30.0)

    def test_11_complete_four_approach_allocation_validity(self):
        """Test 11: End-to-end intersection context generates a fully validated SignalDecision contract."""
        ctx = self._make_context(north=40, south=30, east=20, west=15)
        decision = self.engine.decide(ctx)

        self.assertTrue(decision.is_validated)
        self.assertIsNotNone(decision.validation_result)
        self.assertTrue(decision.validation_result.is_valid)
        self.assertEqual(len(decision.green_allocations), 4)
        for app_id, duration in decision.green_allocations.items():
            self.assertGreaterEqual(duration, 15.0)
            self.assertLessEqual(duration, 60.0)

    def test_12_interview_example_north82_south61_east35_west24(self):
        """Test 12: Verifies the exact scenario from prompt instructions:

        North = 82, South = 61, East = 35, West = 24.
        Highest priority is North -> 60s.
        South -> ~45s (61/82 * 60 = 44.6s -> 45s).
        East -> ~26s (35/82 * 60 = 25.6s -> 26s).
        West -> ~18s (24/82 * 60 = 17.6s -> 18s).
        """
        engine_no_smooth = DecisionEngine(config=DecisionEngineConfig(enable_smoothing=False))
        ctx = self._make_context(north=82, south=61, east=35, west=24)
        decision = engine_no_smooth.decide(ctx)

        self.assertEqual(decision.selected_approach, "north")
        self.assertEqual(decision.green_allocations["north"], 60.0)
        self.assertAlmostEqual(decision.green_allocations["south"], 45.0, delta=1.0)
        self.assertAlmostEqual(decision.green_allocations["east"], 26.0, delta=1.0)
        self.assertAlmostEqual(decision.green_allocations["west"], 18.0, delta=1.0)

        # Confirm safety validation passed
        self.assertTrue(decision.is_validated)
        total_cycle = sum(decision.green_allocations.values())
        self.assertLessEqual(total_cycle, 240.0)


if __name__ == "__main__":
    unittest.main()
