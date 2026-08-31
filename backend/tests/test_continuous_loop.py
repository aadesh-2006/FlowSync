"""Comprehensive automated tests for the continuous perception-to-control loop."""

import unittest
from datetime import datetime, timezone
from fastapi.testclient import TestClient

from backend.decision.engine import DecisionEngine
from backend.main import app
from backend.models.decision import (
    ApproachTrafficContext,
    IntersectionTrafficContext,
    SignalDecision,
    ValidationResult,
    VehicleCounts,
)
from backend.models.loop import LoopConfig
from backend.models.perception import PerceptionQualityMetrics, TrafficObservation
from backend.services.continuous_controller import ContinuousTrafficController
from backend.services.flowsync_service import FlowSyncService


def create_mock_obs(car: int = 0, bus: int = 0, degraded: bool = False) -> TrafficObservation:
    """Helper to synthesize a valid TrafficObservation contract."""
    counts = {"bus": bus, "car": car, "motorcycle": 0, "truck": 0}
    total = car + bus
    conf = 0.85 if not degraded else 0.05
    return TrafficObservation(
        timestamp=datetime.now(timezone.utc),
        frame_id=1,
        vehicle_counts=counts,
        total_vehicles=total,
        unique_tracked_count=total,
        detections=[],
        quality_metrics=PerceptionQualityMetrics(
            mean_confidence=conf,
            min_confidence=conf,
            max_confidence=conf,
            inference_time_ms=50.0,
            input_frame_count=1,
            processed_frame_count=1,
            effective_fps=10.0,
        ),
        status="normal" if not degraded else "degraded",
    )


class TestContinuousControlLoop(unittest.TestCase):
    """Test suite for continuous temporal traffic control, hysteresis, and lifecycle."""

    @classmethod
    def setUpClass(cls):
        cls.client = TestClient(app)
        cls.service: FlowSyncService = app.state.flowsync_service

    def setUp(self):
        self.service.stop_simulation()
        self.service.reset_state()
        self.controller = self.service.controller
        # Configure tight deterministic intervals for testing: decision interval = 5s, min hold = 5s
        self.controller.config = LoopConfig(
            decision_interval_sec=5.0,
            min_hold_time_sec=5.0,
            hysteresis_threshold=5.0,
            step_delay_sec=0.0,
        )

    def tearDown(self):
        self.service.stop_simulation()
        self.service.reset_state()

    def test_01_multiple_perception_observations_processed(self):
        """Test 1: Loop ingests multiple observations across consecutive steps."""
        self.service.start_simulation()
        obs = {"north": create_mock_obs(car=10)}

        results = self.controller.run_steps(num_steps=3, observation_sequence=[obs, obs, obs])
        self.assertEqual(len(results), 3)
        self.assertEqual(self.controller.current_step, 3)
        self.assertIsNotNone(self.controller.latest_context)

    def test_02_decision_not_generated_on_every_frame(self):
        """Test 2: Decision Engine is gated and does NOT run on every step."""
        self.service.start_simulation()
        obs = {"north": create_mock_obs(car=10)}

        # Run 4 steps (step 1 evaluates initial decision, steps 2, 3, 4 should HOLD)
        results = self.controller.run_steps(num_steps=4, observation_sequence=[obs] * 4)

        eval_count = sum(1 for r in results if r.decision_evaluated)
        hold_count = sum(1 for r in results if r.action == "HOLD_CURRENT_SIGNAL")

        self.assertEqual(eval_count, 1)  # Only initial step evaluated
        self.assertEqual(hold_count, 3)  # Steps 2, 3, 4 held signal

    def test_03_decision_interval_is_respected(self):
        """Test 3: New decision evaluation only triggers after decision_interval_sec."""
        self.service.start_simulation()
        obs = {"north": create_mock_obs(car=15)}

        # Interval is 5 steps. Steps 1 to 6.
        # Step 1: Evaluates (initial)
        # Steps 2, 3, 4, 5: HOLD
        # Step 6: 5 seconds have elapsed -> Evaluates second decision!
        results = self.controller.run_steps(num_steps=6, observation_sequence=[obs] * 6)

        self.assertTrue(results[0].decision_evaluated)
        self.assertFalse(results[1].decision_evaluated)
        self.assertFalse(results[2].decision_evaluated)
        self.assertFalse(results[3].decision_evaluated)
        self.assertFalse(results[4].decision_evaluated)
        self.assertTrue(results[5].decision_evaluated)

    def test_04_signal_decision_is_held_for_intended_duration(self):
        """Test 4: Active green is held without premature phase switching."""
        self.service.start_simulation()
        obs = {"north": create_mock_obs(car=20)}

        results = self.controller.run_steps(num_steps=3, observation_sequence=[obs] * 3)

        self.assertEqual(self.controller.active_approach, "north")
        self.assertGreater(results[2].remaining_green_sec, 0.0)
        self.assertEqual(results[2].action, "HOLD_CURRENT_SIGNAL")

    def test_05_repeated_equivalent_decisions_do_not_cause_signal_switching(self):
        """Test 5: If candidate decision selects same active approach, signal extends without yellow cycling."""
        self.service.start_simulation()
        obs = {"north": create_mock_obs(car=25)}

        # Run 6 steps to reach 2nd decision evaluation
        results = self.controller.run_steps(num_steps=6, observation_sequence=[obs] * 6)

        # 6th step re-evaluates, sees North is still dominant
        r6 = results[5]
        self.assertTrue(r6.decision_evaluated)
        self.assertEqual(r6.action, "EXTEND_CURRENT_GREEN")
        self.assertEqual(self.controller.total_switches_actuated, 0)

    def test_06_changing_traffic_eventually_causes_new_decision(self):
        """Test 6: Traffic buildup on another arm causes corridor switch with yellow clearance."""
        self.service.start_simulation()

        # Steps 1-5: North has heavy traffic (car=30)
        north_heavy = {"north": create_mock_obs(car=30), "west": create_mock_obs(car=2)}
        self.controller.run_steps(num_steps=5, observation_sequence=[north_heavy] * 5)
        self.assertEqual(self.controller.active_approach, "north")

        # Steps 6-11: Massive traffic surge on West (car=60), North drops to 2
        west_surge = {"north": create_mock_obs(car=2), "west": create_mock_obs(car=60)}
        results = self.controller.run_steps(num_steps=6, observation_sequence=[west_surge] * 6)

        # At the decision interval, West is selected and switch is executed!
        self.assertEqual(self.controller.active_approach, "west")
        self.assertEqual(self.controller.total_switches_actuated, 1)

    def test_07_invalid_decision_not_sent_to_sumo(self):
        """Test 7: Unsafe decision is rejected by Safety Validator and blocked from actuation."""
        self.service.start_simulation()

        class FaultyEngine(DecisionEngine):
            def decide(self, context):
                return SignalDecision(
                    selected_approach="east",
                    green_allocations={"east": 999.0, "north": 0.0, "south": 0.0, "west": 0.0},
                    priority_scores={"east": 100.0, "north": 0.0, "south": 0.0, "west": 0.0},
                    is_validated=False,
                    validation_result=ValidationResult(is_valid=False, reason="Violation: 999s exceeds 60s max"),
                )

        orig_engine = self.controller.decision_engine
        try:
            self.controller.decision_engine = FaultyEngine()
            step_res = self.controller.execute_step()

            self.assertEqual(step_res.action, "VALIDATION_REJECTED")
            self.assertIn("rejected", step_res.explanation.lower())
            self.assertNotEqual(self.controller.active_approach, "east")
        finally:
            self.controller.decision_engine = orig_engine

    def test_08_perception_degradation_triggers_safe_fallback(self):
        """Test 8: Degraded perception feeds activate safe fixed fallback without aggressive timing."""
        self.service.start_simulation()
        degraded_obs = {
            "north": create_mock_obs(car=50, degraded=True),
            "south": create_mock_obs(car=50, degraded=True),
        }

        step_res = self.controller.execute_step(observation_override=degraded_obs)

        self.assertTrue(step_res.decision_evaluated)
        self.assertIsNotNone(self.controller.latest_decision)
        self.assertEqual(self.controller.latest_decision.strategy, "safe_fixed_fallback")
        # Equal safe 30s allocations
        self.assertEqual(self.controller.latest_decision.green_allocations["north"], 30.0)
        self.assertEqual(self.controller.latest_decision.green_allocations["west"], 30.0)

    def test_09_one_failed_cycle_does_not_kill_control_loop(self):
        """Test 9: An unexpected error on one step is logged and recovered on subsequent steps."""
        self.service.start_simulation()

        # Execute normal step
        r1 = self.controller.execute_step()
        self.assertEqual(self.controller.consecutive_errors, 0)

        # Simulate transient error in decision engine
        class ErrorEngine(DecisionEngine):
            def decide(self, context):
                raise RuntimeError("Transient sensor read error")

        orig = self.controller.decision_engine
        try:
            self.controller.decision_engine = ErrorEngine()
            # Force evaluation
            self.controller.last_decision_sim_time = -999.0
            r2 = self.controller.execute_step()
            self.assertEqual(r2.action, "ERROR_FALLBACK")
            self.assertEqual(self.controller.consecutive_errors, 1)
        finally:
            self.controller.decision_engine = orig

        # Next step recovers cleanly
        r3 = self.controller.execute_step()
        self.assertIn(r3.action, ["HOLD_CURRENT_SIGNAL", "EXTEND_CURRENT_GREEN"])

    def test_10_sumo_traci_connection_is_reused(self):
        """Test 10: Process and connection remain open across multiple steps."""
        self.service.start_simulation()
        t0 = self.service.sim.get_time()

        self.controller.run_steps(num_steps=5)
        t1 = self.service.sim.get_time()

        self.assertGreater(t1, t0)
        self.assertTrue(self.service.sim.is_running)

    def test_11_start_cannot_accidentally_create_duplicate_loops(self):
        """Test 11: Invoking start multiple times is idempotent and prevents duplicate threads."""
        self.service.start_simulation()
        self.controller.start_background_loop()
        self.assertTrue(self.controller.is_running)
        t1 = self.controller._thread

        # Second start call
        self.controller.start_background_loop()
        t2 = self.controller._thread

        self.assertIs(t1, t2)  # Identical thread, no second thread spawned
        self.controller.stop_background_loop()

    def test_12_stop_shuts_the_loop_down_cleanly(self):
        """Test 12: Stopping background loop cleanly joins thread and reports idle."""
        self.service.start_simulation()
        self.controller.start_background_loop()
        self.assertTrue(self.controller.is_running)

        self.controller.stop_background_loop(timeout_sec=2.0)
        self.assertFalse(self.controller.is_running)

        status = self.controller.get_status()
        self.assertFalse(status.is_running)
        self.assertEqual(status.state, "idle")


if __name__ == "__main__":
    unittest.main()
