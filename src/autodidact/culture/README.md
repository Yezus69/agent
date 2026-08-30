# Culture boundary

`autodidact.culture` is the pixel-only boundary to the local vision-language
model. It does not download or launch a model server. The occupant and
loopback OpenAI-compatible endpoint are pinned under `culture.vlm` in
`configs/models.yaml`; process supervision belongs to the orchestrator.

The transport accepts only RGB `uint8` arrays or explicit image `Path`s and
caps each encoded JSON request at 16 MiB. Structured replies are
schema-validated and malformed model output gets at most three total attempts.
Only the latest malformed reply is retained for correction, in a bounded
excerpt, so retries cannot accumulate an unbounded conversation around the
original images. Network/server failures, protocol failures, and exhausted
structured-output failures have distinct exception types. A local server's
bounded JSON error detail is preserved in the network/server exception.

Menu and seed roles produce bounded `MacroCommand`s. The response schema is
specialized to the selected controller and tick rate, every button command
ends with a release tick, and every run has simulation-time and decision-count
limits. `declared_done` means only that the acting model asked to stop. It is
not a `Verdict` and must never grant reward or self-imitation credit.

## Compiled checkers and reward

The Checker Author returns a schema-constrained source draft. Publication
validates a closed Python surface and creates an immutable
`game/checker_name@vN` artifact; behavior changes require a new version. The
worker receives only copied RGB frames and JSON predicate parameters, runs in
an isolated subprocess with restricted builtins/imports, and must return the
shared `PredicateReturn` contract. This is fault containment for locally
generated code, not a native-code security boundary.

An Auditor-labelled validation set must contain at least the configured number
of distinct, self-generated clip IDs, each carrying `EpisodeMeta` provenance and
both achieved and failed outcomes. The validation digest binds source, pixels,
parameters, labels, provenance, and checker results. Only a catalog-validated
artifact with that exact digest can bind to its checker reward channel.

The implementation lives in `autodidact.culture.checkers`,
`autodidact.culture.judges`, and `autodidact.culture.reward_registry`.
`RewardRegistry` is the sole issuer of learner-consumable `RegisteredReward`
tensors. Channels have closed checker, VLM-verdict, or intrinsic sources;
finite caps; explicit decay; and irreversible suspension. `RewardIssuer`
capabilities stay on the judging side; learners can only materialize checked
clones from opaque registered wrappers. Checker and VLM
judges persist contract-validated verdicts under ledger event IDs that bind the
pixel-clip digest and judging authority. The drift tracker
accepts only judgments for the same pixel-clip digest and checker binding, then
records a deterministic alarm before suspending a checker whose VLM spot-check
disagreement is strictly above the configured limit.

Run the hardware-free suite with:

```powershell
python -m pytest tests/test_culture.py tests/test_culture_macros.py tests/test_culture_pilot.py tests/test_culture_prompts.py
```

Run the WP-10 acceptance and focused regressions with:

```powershell
python -m pytest tests/test_judges.py
python -m pytest tests/test_reward_registry.py tests/test_checker_pipeline.py tests/test_judge_flow.py
python -m ci_guards.check
```

## Live capability suite

Live VLM checks are opt-in:

```powershell
$env:AUTODIDACT_CULTURE_ACCEPTANCE = "1"
$env:AUTODIDACT_CULTURE_HUD_FIXTURE = "C:\path\to\hud-fixtures.json"
python -m pytest tests/test_culture.py
```

Generate that manifest from a fresh native save (the output directory must not
already exist):

```powershell
$env:AUTODIDACT_CULTURE_ARTIFACT_DIR = "C:\durable\culture-artifacts"
$manifest = python -m autodidact.culture.hud_fixture `
  --output-dir "$env:AUTODIDACT_CULTURE_ARTIFACT_DIR\hud-fixture-wp04"
$env:AUTODIDACT_CULTURE_HUD_FIXTURE = $manifest.Trim()
```

The generator boots through a fixture-only, versioned SM64 choreography
manifest whose SHA-256 is bound into `capture-config.json`. Every scripted
segment preserves the continuous first attempt, checks its destination from
that segment's own full-resolution pixels, retries from a public save-state
checkpoint on mismatch, and then uses bounded single-frame VLM ground
navigation toward the same waypoint. Adaptive steps retain only pixel-verified
safe route progress and roll back any off-route candidate. The runtime Menu
Pilot remains game-agnostic and does not import this fixture tooling.

The Seed Player establishes labeled HUD milestones, which are branched with
the public device save-state API. Every final branch is restored and rechecked
for both the expected HUD and a visibly playable Bob-omb Battlefield scene
before publication. The generator never reads save data, RAM, telemetry, or
external images. Publication is staged next to the destination and renamed
only after all 20 RGB PNGs, provenance records, digests, and the manifest have
been written.

HUD reads include the complete framebuffer plus unresized top-quarter coin and
star close-ups derived from those same pixels. The close-ups are verifier-only:
only the adapter's complete canonical frames are published in the manifest, and
their normalized crop boxes are bound into `capture-config.json`.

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

## Launching the pinned server (model pin verified 2026-08-29)

The orchestrator will own this; until then, launch manually. `--jinja` is
required — without it the model's chat template breaks structured output
(`CultureOutputError` after 3 attempts). Verified command on this box:

    CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=2 \
    C:/Users/Asav/tools/llamacpp/llama-server.exe \
      -m  <hf-cache>/gemma-4-26B-A4B-it-Q4_0.gguf \
      --mmproj <hf-cache>/mmproj-gemma-4-26B-A4B-it-Q8_0.gguf \
      --port 8090 --host 127.0.0.1 -ngl 99 -np 1 -c 16384 \
      --image-max-tokens 1120 --jinja

where <hf-cache> is the snapshot under
`~/.cache/huggingface/hub/models--ggml-org--gemma-4-26b-a4b-it-GGUF`.
Health: GET http://127.0.0.1:8090/health -> {"status":"ok"} (~30 s load).
The 16 MiB transport limit bounds outbound HTTP bodies, not VLM context
tokens. The fixture and pilot make multi-image requests (HUD evidence uses
three images; visual history can use four), so `-c 8192` leaves too little
headroom for image tokens, the chat template, JSON Schema, correction context,
and output. Keep
the dedicated server at `-np 1`, use at least `-c 16384`, and retain the
per-image token cap above. If llama.cpp returns HTTP 400 with an
exceeded-context message, raise `-c`; client-side byte limits cannot calculate
projector token usage. Do not rely on `--context-shift` for these stateless
requests.
Note: CUDA_VISIBLE_DEVICES uses PCI order here; device 0 is the 2080 Ti,
devices 1-2 are the 4090s. Live acceptance additionally requires
AUTODIDACT_CULTURE_ARTIFACT_DIR (durable dir) and
AUTODIDACT_CULTURE_HUD_FIXTURE (the manifest printed by the generator above).
