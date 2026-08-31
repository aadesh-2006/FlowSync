"""Simulation package.

Contains SUMO/TraCI-specific integration code and simulation lifecycle management.
Controllers and general business logic must not depend directly on TraCI.
"""

from backend.simulation.client import SUMOSimulator
from backend.simulation.signal_actuator import SignalActuator

__all__ = ["SUMOSimulator", "SignalActuator"]
