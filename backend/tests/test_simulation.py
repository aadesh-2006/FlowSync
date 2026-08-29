"""Integration tests for SUMO + TraCI simulation layer."""

import unittest
from pathlib import Path

from backend.simulation.client import SUMOSimulator

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
CONFIG_PATH = PROJECT_ROOT / "simulation" / "intersection.sumocfg"


class TestSUMOSimulationIntegration(unittest.TestCase):
    """Integration test suite ensuring SUMO executes and TraCI interacts correctly."""

    def test_sumo_lifecycle_and_traffic_light_control(self):
        """Verify starting SUMO, stepping, reading/modifying traffic light state, and closing."""
        sim = SUMOSimulator(config_path=CONFIG_PATH, gui=False, step_length=1.0)
        try:
            sim.start()
            self.assertTrue(sim.is_running)

            # Step 1: Check simulation time advances
            t1 = sim.step()
            self.assertEqual(t1, 1.0)

            # Step 2: Check traffic light detection
            tls_ids = sim.get_traffic_light_ids()
            self.assertIn("C", tls_ids)

            # Step 3: Verify initial phase (North-South green)
            initial_phase = sim.get_traffic_light_phase("C")
            self.assertEqual(initial_phase, 0)
            initial_state = sim.get_traffic_light_state("C")
            self.assertTrue(initial_state.startswith("GGG"))

            # Step 4: Step forward to allow vehicles to depart
            for _ in range(5):
                sim.step()

            veh_count = sim.get_vehicle_count()
            self.assertGreater(veh_count, 0, "Vehicles should be active in the network")

            # Step 5: Test changing traffic light phase via TraCI
            sim.set_traffic_light_phase("C", 2)
            sim.step()

            new_phase = sim.get_traffic_light_phase("C")
            self.assertEqual(new_phase, 2, "Traffic light phase should have updated to 2")
            new_state = sim.get_traffic_light_state("C")
            self.assertTrue(new_state.startswith("rrr"), "North-South should now be red")

        finally:
            sim.close()
            self.assertFalse(sim.is_running)


if __name__ == "__main__":
    unittest.main()
