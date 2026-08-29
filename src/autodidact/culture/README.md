# Culture boundary

`autodidact.culture` is the pixel-only boundary to the local vision-language
model. It does not download or launch a model server. The occupant and
loopback OpenAI-compatible endpoint are pinned under `culture.vlm` in
`configs/models.yaml`; process supervision belongs to the orchestrator.

The transport accepts only RGB `uint8` arrays or explicit image `Path`s.
Structured replies are schema-validated and malformed model output gets at
most three total attempts. Network/server failures, protocol failures, and
exhausted structured-output failures have distinct exception types.

Menu and seed roles produce bounded `MacroCommand`s. The response schema is
specialized to the selected controller and tick rate, every button command
ends with a release tick, and every run has simulation-time and decision-count
limits. `declared_done` means only that the acting model asked to stop. It is
not a `Verdict` and must never grant reward or self-imitation credit.

Run the hardware-free suite with:

```powershell
python -m pytest tests/test_culture.py tests/test_culture_macros.py tests/test_culture_pilot.py tests/test_culture_prompts.py
```

## Live capability suite

Live VLM checks are opt-in:

```powershell
$env:AUTODIDACT_CULTURE_ACCEPTANCE = "1"
$env:AUTODIDACT_CULTURE_HUD_FIXTURE = "C:\path\to\hud-fixtures.json"
python -m pytest tests/test_culture.py
```

The HUD manifest must contain exactly the configured number of internally
generated frames:

```json
{
  "source": "self_generated_runtime",
  "cases": [
    {
      "image": "frames/000.png",
      "image_sha256": "<lowercase SHA-256 of the PNG>",
      "expected": {"star_count": 0, "coin_count": 0},
      "episode_meta": {
        "episode_id": "hud-capture-001",
        "source": "director_seed",
        "config_hash": "<lowercase SHA-256 of the capture config>",
        "adapter": "sm64-native",
        "speed_x": 1.0,
        "save_slot_origin": null
      },
      "frame_index": 0,
      "t_game_ms": 0
    }
  ]
}
```

Image paths are relative to the manifest and may not escape its directory.
Every image must match its digest, use a canonical `Observation` frame shape,
and carry valid episode/config/frame provenance. The live Menu Pilot test
additionally requires `AUTODIDACT_NATIVE_ACCEPTANCE=1` and an existing durable
artifact directory in `AUTODIDACT_CULTURE_ARTIFACT_DIR`. It stores the final
frame, model pin, verifier prompt, and blinded responses there. That test
starts a real native fleet and must only be enabled with the owner's explicit
approval.
