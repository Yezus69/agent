"""Run control for the AUTODIDACT process graph.

This package owns lifecycle and policy.  It deliberately does not manufacture
an integration runtime: :mod:`autodidact.orchestrator.run` requires an explicit
factory until the collection and learner data plane is wired.
"""

from .boot import (
    BootCapabilityVerificationError,
    BootCertificationError,
    BootFrameVerificationError,
    BootRecord,
    BootRecordReplayer,
    BootReplayCancelled,
    BootReplayResult,
    BootTerminalVerificationError,
    BootVerifierVerificationError,
    LoadedBootRecord,
    UncertifiedBootRecordError,
    load_boot_record,
)
from .anchors import (
    AnchorPublicationError,
    RuntimeAnchorCoordinator,
)
from .config import RuntimeConfig, RuntimeConfigurationError, load_runtime_config
from .lifecycle import (
    CancellationToken,
    RuntimeCounters,
    ServiceBinding,
    ServiceLifecycle,
)
from .seeding import (
    ActiveSeedLineageError,
    RuntimeSeedDevice,
    RuntimeSeedLineageScope,
    RuntimeSeedStartController,
    SeedStartCancelled,
)

__all__ = [
    "BootRecord",
    "BootRecordReplayer",
    "BootReplayCancelled",
    "BootReplayResult",
    "BootTerminalVerificationError",
    "BootCapabilityVerificationError",
    "BootCertificationError",
    "BootFrameVerificationError",
    "BootVerifierVerificationError",
    "ActiveSeedLineageError",
    "AnchorPublicationError",
    "CancellationToken",
    "RuntimeConfig",
    "RuntimeConfigurationError",
    "RuntimeCounters",
    "RuntimeAnchorCoordinator",
    "RuntimeSeedDevice",
    "RuntimeSeedLineageScope",
    "RuntimeSeedStartController",
    "SeedStartCancelled",
    "LoadedBootRecord",
    "ServiceBinding",
    "ServiceLifecycle",
    "UncertifiedBootRecordError",
    "load_boot_record",
    "load_runtime_config",
]
