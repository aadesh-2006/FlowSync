"""TraCI client wrapper for controlling Eclipse SUMO simulations.

This module isolates all SUMO/TraCI interaction to the simulation layer.
Higher layers (services, controllers, decision engine) interact through
structured Python methods and models rather than raw TraCI calls.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Any, Dict, List, Optional

import sumolib
import traci

logger = logging.getLogger(__name__)


def _ensure_sumo_environment() -> None:
    """Ensure SUMO_HOME and PATH are configured for SUMO binary discovery."""
    if "SUMO_HOME" not in os.environ:
        for candidate in [
            r"C:\Program Files (x86)\Eclipse\Sumo",
            r"C:\Program Files\Eclipse\Sumo",
            "/usr/share/sumo",
            "/usr/local/share/sumo",
        ]:
            if os.path.exists(candidate):
                os.environ["SUMO_HOME"] = candidate
                break

    sumo_home = os.environ.get("SUMO_HOME")
    if sumo_home:
        bin_dir = os.path.join(sumo_home, "bin")
        current_path = os.environ.get("PATH", "")
        if bin_dir not in current_path:
            os.environ["PATH"] = bin_dir + os.pathsep + current_path


class SUMOSimulator:
    """Manages the lifecycle and TraCI interaction with a SUMO simulation."""

    def __init__(
        self,
        config_path: str | Path,
        gui: bool = False,
        step_length: float = 1.0,
        additional_args: Optional[List[str]] = None,
    ) -> None:
        """Initialize the simulator with configuration and options.

        Args:
            config_path: Path to the .sumocfg file.
            gui: If True, launch sumo-gui instead of headless sumo.
            step_length: Simulation step length in seconds (default 1.0s).
            additional_args: Extra command-line arguments to pass to SUMO.
        """
        _ensure_sumo_environment()
        self.config_path = Path(config_path).resolve()
        if not self.config_path.exists():
            raise FileNotFoundError(f"SUMO configuration not found: {self.config_path}")

        self.gui = gui
        self.step_length = step_length
        self.additional_args = additional_args or []
        self._is_running = False

    @property
    def is_running(self) -> bool:
        """Return True if TraCI connection is currently active."""
        return self._is_running

    def start(self) -> None:
        """Start the SUMO process and establish the TraCI connection."""
        if self._is_running:
            logger.warning("Simulation is already running.")
            return

        binary_name = "sumo-gui" if self.gui else "sumo"
        sumo_binary = sumolib.checkBinary(binary_name)

        cmd = [
            sumo_binary,
            "-c",
            str(self.config_path),
            "--step-length",
            str(self.step_length),
            "--waiting-time-memory",
            "1000",
        ]

        if self.gui:
            cmd.extend(["--start", "true"])

        cmd.extend(self.additional_args)

        logger.info("Starting SUMO with command: %s", " ".join(cmd))
        traci.start(cmd)
        self._is_running = True
        logger.info("Connected to SUMO via TraCI successfully.")

    def step(self) -> float:
        """Advance the simulation by one step.

        Returns:
            Current simulation time in seconds.
        """
        if not self._is_running:
            raise RuntimeError("Cannot step: simulation is not running.")
        traci.simulationStep()
        return self.get_time()

    def get_time(self) -> float:
        """Get current simulation time in seconds."""
        if not self._is_running:
            return 0.0
        return float(traci.simulation.getTime())

    # --- Traffic Light Controls ---

    def get_traffic_light_ids(self) -> List[str]:
        """Return IDs of all traffic lights in the network."""
        if not self._is_running:
            return []
        return list(traci.trafficlight.getIDList())

    def get_traffic_light_state(self, tls_id: str) -> str:
        """Get current red-yellow-green state string (e.g. 'GGGggrrrrrGGGggrrrrr')."""
        if not self._is_running:
            raise RuntimeError("Simulation not running.")
        return traci.trafficlight.getRedYellowGreenState(tls_id)

    def get_traffic_light_phase(self, tls_id: str) -> int:
        """Get current active phase index for the traffic light."""
        if not self._is_running:
            raise RuntimeError("Simulation not running.")
        return int(traci.trafficlight.getPhase(tls_id))

    def set_traffic_light_phase(self, tls_id: str, phase_index: int) -> None:
        """Change the traffic light to a specific phase index defined in the program."""
        if not self._is_running:
            raise RuntimeError("Simulation not running.")
        traci.trafficlight.setPhase(tls_id, phase_index)
        logger.info("Traffic light '%s' switched to phase %d", tls_id, phase_index)

    def set_traffic_light_state(self, tls_id: str, state_string: str) -> None:
        """Directly override the red-yellow-green light state string."""
        if not self._is_running:
            raise RuntimeError("Simulation not running.")
        traci.trafficlight.setRedYellowGreenState(tls_id, state_string)
        logger.info("Traffic light '%s' state set to: %s", tls_id, state_string)

    def set_phase_duration(self, tls_id: str, duration_sec: float) -> None:
        """Set the duration in seconds for the currently active phase."""
        if not self._is_running:
            raise RuntimeError("Simulation not running.")
        traci.trafficlight.setPhaseDuration(tls_id, float(duration_sec))
        logger.info("Traffic light '%s' phase duration set to %.1fs", tls_id, duration_sec)

    # --- Vehicle Telemetry ---

    def get_vehicle_ids(self) -> List[str]:
        """Get IDs of all vehicles currently active in the simulation."""
        if not self._is_running:
            return []
        return list(traci.vehicle.getIDList())

    def get_vehicle_count(self) -> int:
        """Get total number of active vehicles currently in the network."""
        if not self._is_running:
            return 0
        return int(traci.vehicle.getIDCount())

    def get_vehicle_details(self, veh_id: str) -> Dict[str, Any]:
        """Retrieve telemetry for a specific vehicle."""
        if not self._is_running:
            raise RuntimeError("Simulation not running.")
        return {
            "vehicle_id": veh_id,
            "speed": round(float(traci.vehicle.getSpeed(veh_id)), 2),
            "position": traci.vehicle.getPosition(veh_id),
            "lane_id": traci.vehicle.getLaneID(veh_id),
            "lane_position": round(float(traci.vehicle.getLanePosition(veh_id)), 2),
            "waiting_time": round(float(traci.vehicle.getWaitingTime(veh_id)), 2),
            "route_id": traci.vehicle.getRouteID(veh_id),
            "type_id": traci.vehicle.getTypeID(veh_id),
        }

    def get_active_vehicles(self) -> List[Dict[str, Any]]:
        """Retrieve details for all currently running vehicles."""
        return [self.get_vehicle_details(vid) for vid in self.get_vehicle_ids()]

    # --- Lifecycle Cleanup ---

    def close(self) -> None:
        """Cleanly close the TraCI connection and shut down the SUMO instance."""
        if self._is_running:
            try:
                traci.close()
                logger.info("TraCI connection closed cleanly.")
            except Exception as exc:
                logger.warning("Error during TraCI close: %s", exc)
            finally:
                self._is_running = False

    def __enter__(self) -> SUMOSimulator:
        self.start()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()
