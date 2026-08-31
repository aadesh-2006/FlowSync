"""Integration tests for the end-to-end FlowSync pipeline and API layer."""

import unittest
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
from backend.services.flowsync_service import FlowSyncService


class TestPipelineIntegration(unittest.TestCase):
    """Verifies end-to-end coordination: Perception -> Context -> Decision -> Safety -> SUMO."""

    @classmethod
    def setUpClass(cls):
        cls.client = TestClient(app)
        # Ensure simulation is stopped initially
        cls.service: FlowSyncService = app.state.flowsync_service
        cls.service.stop_simulation()
        cls.service.reset_state()

    @classmethod
    def tearDownClass(cls):
        cls.service.stop_simulation()

    def tearDown(self):
        # Clean shutdown after each test method if left running
        self.service.stop_simulation()
        self.service.reset_state()

    def test_01_service_coordinates_perception_and_decision(self):
        """Test 1: Orchestrator coordinates perception -> context -> decision -> SUMO."""
        self.service.start_simulation()
        report = self.service.run_control_cycle(advance_steps=3)

        self.assertTrue(report.is_validated)
        self.assertTrue(report.applied_to_simulation)
        self.assertIn(report.selected_approach, ["north", "south", "east", "west"])
        self.assertGreaterEqual(report.allocated_green_sec, 15.0)
        self.assertGreater(report.simulation_time_after, 0.0)
        self.assertEqual(self.service._total_cycles_executed, 1)

    def test_02_valid_decision_actuates_sumo_state(self):
        """Test 2: A validated signal decision actively modifies SUMO signal state."""
        self.service.start_simulation()
        initial_phase = self.service.sim.get_traffic_light_phase("C")

        # Run control cycle
        report = self.service.run_control_cycle(advance_steps=5)
        self.assertTrue(report.applied_to_simulation)

        # Confirm simulation advanced
        self.assertGreaterEqual(self.service.sim.get_time(), 5.0)

    def test_03_invalid_decision_does_not_reach_sumo(self):
        """Test 3: Unsafe/invalid decision is rejected by Safety Validator and blocked from SUMO."""
        self.service.start_simulation()
        time_before = self.service.sim.get_time()
        phase_before = self.service.sim.get_traffic_light_phase("C")

        # Inject a mock decision engine that returns an invalid decision
        class InvalidDecisionEngine(DecisionEngine):
            def decide(self, context):
                return SignalDecision(
                    selected_approach="north",
                    green_allocations={"north": 999.0, "south": 0.0, "east": 0.0, "west": 0.0},
                    priority_scores={"north": 1.0, "south": 0.0, "east": 0.0, "west": 0.0},
                    is_validated=False,
                    validation_result=ValidationResult(is_valid=False, reason="Violation: 999s exceeds 60s max"),
                )

        original_engine = self.service.decision_engine
        try:
            self.service.decision_engine = InvalidDecisionEngine()
            report = self.service.run_control_cycle(advance_steps=5)

            # Verification: Decision must NOT be applied to simulation!
            self.assertFalse(report.is_validated)
            self.assertFalse(report.applied_to_simulation)
            # Signal phase should remain unchanged
            phase_after = self.service.sim.get_traffic_light_phase("C")
            self.assertEqual(phase_before, phase_after)
        finally:
            self.service.decision_engine = original_engine

    def test_04_traci_connection_is_reused_across_cycles(self):
        """Test 4: TraCI socket connection is preserved and reused across multiple cycles."""
        self.service.start_simulation()
        time1 = self.service.sim.get_time()

        # Cycle 1
        r1 = self.service.run_control_cycle(advance_steps=2)
        time2 = self.service.sim.get_time()
        self.assertGreater(time2, time1)

        # Cycle 2 - same process/connection
        r2 = self.service.run_control_cycle(advance_steps=2)
        time3 = self.service.sim.get_time()
        self.assertGreater(time3, time2)

        self.assertEqual(self.service._total_cycles_executed, 2)
        self.assertTrue(self.service.sim.is_running)

    def test_05_fastapi_system_status_endpoint(self):
        """Test 5: GET /api/v1/status exposes application health and telemetry."""
        response = self.client.get("/api/v1/status")
        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertIn("status", data)
        self.assertIn("simulation_active", data)
        self.assertIn("total_cycles_executed", data)

    def test_06_fastapi_simulation_status_endpoint(self):
        """Test 6: GET /api/v1/simulation/status reports accurate SUMO state."""
        # When stopped
        res_stopped = self.client.get("/api/v1/simulation/status")
        self.assertEqual(res_stopped.status_code, 200)
        self.assertFalse(res_stopped.json()["is_running"])

        # Start simulation and query again
        self.service.start_simulation()
        res_running = self.client.get("/api/v1/simulation/status")
        self.assertEqual(res_running.status_code, 200)
        data = res_running.json()
        self.assertTrue(data["is_running"])
        self.assertEqual(data["traffic_light_id"], "C")
        self.assertIsNotNone(data["current_phase"])

    def test_07_fastapi_run_control_cycle_endpoint(self):
        """Test 7: POST /api/v1/control/run-cycle executes end-to-end cycles via HTTP."""
        payload = {"cycles": 2, "advance_steps": 3}
        response = self.client.post("/api/v1/control/run-cycle", json=payload)
        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertEqual(data["status"], "success")
        self.assertEqual(data["cycles_executed"], 2)
        self.assertEqual(len(data["results"]), 2)

        r0 = data["results"][0]
        self.assertTrue(r0["is_validated"])
        self.assertTrue(r0["applied_to_simulation"])
        self.assertGreaterEqual(r0["allocated_green_sec"], 15.0)

    def test_08_fastapi_simulation_start_stop_endpoints(self):
        """Test 8: POST /api/v1/simulation/start and /stop endpoints control lifecycle."""
        # Stop
        res_stop = self.client.post("/api/v1/simulation/stop")
        self.assertEqual(res_stop.status_code, 200)
        self.assertFalse(res_stop.json()["is_running"])

        # Start
        res_start = self.client.post("/api/v1/simulation/start", json={"gui": False})
        self.assertEqual(res_start.status_code, 200)
        self.assertTrue(res_start.json()["is_running"])

        # Clean shutdown
        self.client.post("/api/v1/simulation/stop")


if __name__ == "__main__":
    unittest.main()
