"""Simulation package.

Contains SUMO/TraCI-specific integration code and simulation lifecycle management.
Controllers and general business logic must not depend directly on TraCI.
"""

from backend.simulation.client import SUMOSimulator

__all__ = ["SUMOSimulator"]
