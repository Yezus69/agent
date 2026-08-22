"""GOLDEN — one HTTP client contract serves llama.cpp and MLX-VLM."""

from __future__ import annotations

import os
import sys
from pathlib import Path
from unittest.mock import patch

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "scripts" / "core"))

from vlm import _add_api_model  # noqa: E402


def test_optional_openai_model_field() -> None:
    original = {"messages": []}
    with patch.dict(os.environ, {}, clear=True):
        assert _add_api_model(dict(original)) == original
    model = "mlx-community/gemma-4-26b-a4b-it-4bit"
    with patch.dict(os.environ, {"SM64RL_VLM_MODEL": model}):
        payload = _add_api_model({
            **original,
            "chat_template_kwargs": {"enable_thinking": False},
        })
    assert payload == {
        "messages": [],
        "model": model,
        "chat_template_kwargs": {"enable_thinking": False},
        "enable_thinking": False,
    }
    print("PASS llama.cpp stays unchanged; MLX-VLM receives its model id")


if __name__ == "__main__":
    test_optional_openai_model_field()
    print("ALL PASS VLM transport")
