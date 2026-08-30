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
python -m pytest `
  tests/test_culture.py `
  tests/test_culture_macros.py `
  tests/test_culture_pilot.py `
  tests/test_culture_prompts.py `
  tests/test_hud_fixture_bootstrap.py `
  tests/test_hud_ocr.py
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
$env:AUTODIDACT_CULTURE_HUD_FIXTURE = "C:\path\to\hud-fixture-wp04c\manifest.json"
python -m pytest tests/test_culture.py
```

WP-04 live certification is a during-training measurement, not a prerequisite
for training. The intended concrete runtime will wait until a normal run from
power-on reaches a course and its scene gate recognizes that first. The tested
anchor coordinator will then call `mint_scene_anchor` against that device's
current state; no external state is loaded before capture. No concrete runtime
factory is configured yet, so this live handoff has not run.

Anchor schema v2 binds a content-derived `anchor_id`, run and place identity,
the episode's validated internal provenance, the observed game time, and either
direct power-on origin or a content-addressed parent earned anchor. It makes no
claim about HUD counter values; those are established later from pixels by the
fixture's deterministic OCR and Auditor quorum. State, scene image, and manifest
digests remain independently checkable. The public scene-anchor minting CLI is
disabled: an operator, coding agent, or VLM cannot supply a state file, assert
reachability, or attach trusted labels outside the running system.
Gameplay fixture episodes use that stable `anchor_id` as
`EpisodeMeta.save_slot_origin`; the capture config separately retains the
anchor manifest and state digests for byte-level verification.

After a future integrated run has automatically published the first eligible
anchor, read its `manifest_ref` from the ledger-backed Tier-A `AnchorRecord`
and copy that absolute path verbatim. Capture directories are identity-derived
from the complete capture intent; do not guess or reconstruct their names:

```powershell
$env:AUTODIDACT_CULTURE_ARTIFACT_DIR = "C:\durable\culture-artifacts"
$env:AUTODIDACT_SM64_SCENE_ANCHOR = "<AnchorRecord.manifest_ref>"
```

Generate the zero-skill HUD fixture from that anchor:

```powershell
$fixtureManifest = python -m autodidact.culture.hud_fixture `
  --anchor $env:AUTODIDACT_SM64_SCENE_ANCHOR `
  --output-dir "$env:AUTODIDACT_CULTURE_ARTIFACT_DIR\hud-fixture-wp04c" `
  --max-wall-seconds 600
$env:AUTODIDACT_CULTURE_HUD_FIXTURE = $fixtureManifest.Trim()
```

The schema-v3 fixture manifest contains exactly 20 unique canonical RGB frames:

- 4 fresh file-select frames, structurally labeled with star count zero.
- 4 course-entry frames restored from the anchor whose 0-star/0-coin readings
  are independently established by deterministic OCR and the Auditor quorum.
- 12 frames forming 6 before/after pairs from bounded, seeded spawn-area pad
  babble. Star and coin counts must hold or increase within each pair.

The only controller-driving role is the Menu Pilot, and it stops at the
file-select screen. Course access is always an anchor restore. Gameplay
evidence must pass the in-course scene gate, deterministic pixel OCR, and the
Auditor quorum; the babble labels must also satisfy the same-segment
nondecrease relation. HUD audits include the complete framebuffer plus
unresized top-quarter coin and star close-ups derived from those pixels. Only
complete 640x360 canonical frames are published.

Generation has a wall-clock budget of 600 seconds by default, and
`--max-wall-seconds` refuses any larger value. Menu simulation and decision
counts, per-frame attempts, pair attempts, structured-output retries, and HTTP
requests are independently bounded. A timeout or failed evidence quorum exits
nonzero and removes staging; publication occurs by one final rename only after
the 20 images, provenance, digests, capture config, differential pairs, and
serialized manifest all revalidate.

The live workflow uses these environment variables:

| Variable | Purpose |
|---|---|
| `AUTODIDACT_CULTURE_ARTIFACT_DIR` | Durable runtime output root for earned anchors and native Menu Pilot evidence. |
| `AUTODIDACT_SM64_SCENE_ANCHOR` | Path to an orchestrator-published earned `anchor.json`; fallback when `--anchor` is omitted. |
| `AUTODIDACT_CULTURE_HUD_FIXTURE` | Path to the published HUD `manifest.json` consumed by the live suite. |
| `AUTODIDACT_CULTURE_ACCEPTANCE=1` | Enables live VLM capability tests. |
| `AUTODIDACT_NATIVE_ACCEPTANCE=1` | Additionally enables the real native Menu Pilot test. |

Image paths are relative to the fixture manifest and may not escape its
directory. Every image must match its digest and carry valid
episode/config/frame provenance. The live Menu Pilot test stores its final
frame, model pin, verifier prompt, and blinded responses in the durable artifact
directory. It starts a real native fleet and must only be enabled with the
owner's explicit approval.

## Launching the pinned server (model pin verified 2026-08-29)

The orchestrator will own this; until then, launch manually. `--jinja` is
required — without it the model's chat template breaks structured output
(`CultureOutputError` after 3 attempts). Never select a bare logical `cuda:0`.
This PowerShell command requires the expected RTX 4090 at its verified PCI bus,
then passes its stable UUID to CUDA:

```powershell
$targetPciBusId = "00000000:43:00.0"
$inventory = (
  & nvidia-smi `
    "--query-gpu=uuid,name,pci.bus_id" `
    "--format=csv,noheader,nounits"
) | ConvertFrom-Csv -Header "Uuid", "Name", "PciBusId"
$gpu = @(
  $inventory | Where-Object {
    $nameMatches = $_.Name.Trim() -eq "NVIDIA GeForce RTX 4090"
    $busMatches = $_.PciBusId.Trim() -eq $targetPciBusId
    $nameMatches -and $busMatches
  }
)
if ($gpu.Count -ne 1) {
  throw "Expected exactly one RTX 4090 at PCI bus $targetPciBusId"
}

$cacheRoot = Join-Path $env:USERPROFILE ".cache\huggingface\hub\models--ggml-org--gemma-4-26b-a4b-it-GGUF"
$snapshot = Join-Path $cacheRoot "snapshots\bb4531cda34d1ea09d9814959ed4d5833cf2a4c8"
$server = "C:\Users\Asav\tools\llamacpp\llama-server.exe"
$model = Join-Path $snapshot "gemma-4-26B-A4B-it-Q4_0.gguf"
$projector = Join-Path $snapshot "mmproj-gemma-4-26B-A4B-it-Q8_0.gguf"
foreach ($path in @($server, $model, $projector)) {
  if (-not (Test-Path -LiteralPath $path -PathType Leaf)) {
    throw "Required llama-server artifact is missing: $path"
  }
}

$env:CUDA_DEVICE_ORDER = "PCI_BUS_ID"
$env:CUDA_VISIBLE_DEVICES = $gpu[0].Uuid.Trim()
& $server `
  -m $model `
  --mmproj $projector `
  --port 8090 `
  --host 127.0.0.1 `
  -ngl 99 `
  -np 1 `
  -c 16384 `
  --image-max-tokens 1120 `
  --jinja
```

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
The current PCI inventory is 0A:00.0 = RTX 2080 Ti, 42:00.0 = RTX 4090, and
43:00.0 = RTX 4090. The command validates the selected GPU's name and PCI bus
instead of trusting those logical ordinals. Live acceptance additionally
requires AUTODIDACT_CULTURE_ARTIFACT_DIR (durable dir) and
AUTODIDACT_CULTURE_HUD_FIXTURE (the manifest printed by the generator above).
