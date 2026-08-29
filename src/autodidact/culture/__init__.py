"""Local vision-language culture roles and bounded controller teaching."""

from .config import (
    CULTURE_BACKEND,
    CultureConfigurationError,
    CultureModelSpec,
    load_culture_model_spec,
)
from .macros import (
    ControllerLayout,
    MacroCommand,
    MacroCompilationError,
    MacroCompiler,
    SM64_CONTROLLER,
    macro_command_model,
)
from .pilot import (
    MenuPilot,
    PilotDecision,
    PilotRunResult,
    PilotRunStatus,
    SeedPlayer,
    VisualMacroPilot,
)
from .prompts import (
    PromptAssetError,
    PromptName,
    PromptRenderError,
    PromptTemplate,
    load_prompt,
    render_prompt,
)
from .sm64 import (
    SM64_MENU_OBJECTIVE,
    build_sm64_menu_pilot,
    build_sm64_seed_player,
    sm64_macro_contract,
)
from .transport import (
    CompletionMetrics,
    CultureClient,
    CultureInputError,
    CultureOutputError,
    CultureProtocolError,
    CultureTransportError,
    CultureUnavailableError,
    HttpRequest,
    HttpResponse,
    ModelCompletion,
)

__all__ = [
    "CULTURE_BACKEND",
    "CompletionMetrics",
    "ControllerLayout",
    "CultureClient",
    "CultureConfigurationError",
    "CultureInputError",
    "CultureModelSpec",
    "CultureOutputError",
    "CultureProtocolError",
    "CultureTransportError",
    "CultureUnavailableError",
    "HttpRequest",
    "HttpResponse",
    "MacroCommand",
    "MacroCompilationError",
    "MacroCompiler",
    "MenuPilot",
    "ModelCompletion",
    "PilotDecision",
    "PilotRunResult",
    "PilotRunStatus",
    "PromptAssetError",
    "PromptName",
    "PromptRenderError",
    "PromptTemplate",
    "SM64_CONTROLLER",
    "SM64_MENU_OBJECTIVE",
    "SeedPlayer",
    "VisualMacroPilot",
    "build_sm64_menu_pilot",
    "build_sm64_seed_player",
    "load_culture_model_spec",
    "load_prompt",
    "macro_command_model",
    "render_prompt",
    "sm64_macro_contract",
]
