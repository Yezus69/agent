"""Native-transport substrate kept by the current research direction.

What remains of the inherited v5 package: the action/controller contracts,
sealed TELEMv1 telemetry parsing, native process construction with boot
lineages, the eight-instance environment pool, and the eval savestate pool
the live scripts run on. The ``v5`` package name is retained for import
stability only.
"""

from sm64rl.v5.actions import FactoredAction
from sm64rl.v5.contracts import ActorObservation
from sm64rl.v5.env_pool import ControllerState, EnvironmentPool
from sm64rl.v5.telemetry import TelemetryRecord


__all__ = [
    "ActorObservation",
    "ControllerState",
    "EnvironmentPool",
    "FactoredAction",
    "TelemetryRecord",
]
