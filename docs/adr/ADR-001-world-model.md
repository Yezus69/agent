# ADR-001: DreamerV3 RSSM with semantic targets and registered channels

- Status: accepted
- Date: 2026-08-29
- Scope: `autodidact.worldmodel`

## Context

AUTODIDACT needs a single-GPU latent dynamics model that is usable online by
`P-ACT`, trainable at at least 2.5 gradient steps/s at batch 16 x sequence 64,
and unable to invent a credit path around the canonical registry. The legacy
`scripts/core` model predates the v3 contracts and is not a specification.

The pinned implementation reference is NM512's MIT-licensed PyTorch port of
DreamerV3 at revision `6ef8646d807cd10ce0c88e10a7e943211e7fc44c`. A minimal
audit snapshot and its license are vendored under
`extern/dreamerv3-torch-reference/`; runtime code does not import it.

## Decision

Use a LayerNorm GRU RSSM with 32 groups of 32 categorical variables, 1%
uniform probability mixing, straight-through categorical samples, and
DreamerV3's separated dynamics/representation KL with one-nat free bits. The
production deterministic state is 4096-d and the flattened latent is 5120-d.
Recurrent resets use the pinned reference's exact all-zero deterministic,
categorical, and logit state; the reset-row previous action is ignored.
The seat is fully specified in `configs/models.yaml`; small test occupants use
the identical implementation with reduced widths.

Inputs at each step are the 512-d trainable act-path CNN embedding, the 64-d
audio embedding (exact zeros when audio is absent), and the previous 18-d pad
action. Primary observation supervision is a 768-d frozen DINO feature target:
both cosine distance and MSE are computed in symlog space. Pixels are decoded
to NHWC `160 x 90 x 3` only through an explicitly named audit method. Nothing
in the channel or continuation paths calls the decoder.

Create exactly one scalar symlog head for every channel registered when the
model is constructed. Arbitrary registry names are mapped to safe internal
module keys by SHA-256. Training requires one single-channel
`RegisteredReward` per active head and materializes it only with the same
annotated `RewardRegistry.tensor()` instance. Foreign, aggregated, missing,
extra, newly registered, or suspended capabilities fail closed. Learner code
never obtains an issuer. The trusted judge/fixture boundary is responsible for
issuing capabilities; numeric arrays reopened from replay cannot recreate the
process-local opaque wrapper.

Expose both batch-major filtering and differentiable one-step APIs. `P-ACT`
keeps an `RSSMState` per environment and calls `observe_step`; actor training
calls `imagine_step` in a closed loop so each next goal-conditioned action is
chosen from the newly imagined feature.

## Replay sequence semantics

All shard arrays are step-aligned on their leading dimension. Canonical names
and meanings are:

| Array | Shape suffix | Meaning at index t |
| --- | --- | --- |
| `act_embedding` | `512` | act-path visual embedding of observation t |
| `audio_embedding` | `64` | audio embedding, or omitted for exact zeros |
| `previous_action` | `18` | action that led to observation t |
| `dino_features` | `768` | frozen semantic target for observation t |
| `continue` | scalar | 1 iff the episode continues after t |
| `is_first` | scalar | reset recurrent state before processing t |
| `frame_u8` | `90 x 160 x 3` | optional decoder-audit target only |

Sampling creates independent truncated-BPTT windows. A loader copies mmap
views, forces the first sampled row to `is_first=true`, and zeros its previous
action. Reset flags inside a window remain intact. This defines shard/window
boundaries without inferring state from the legacy stack. Short episode-tail
shards are right-padded with zeros (and reset flags), while an explicit
`loss_mask` excludes every padded row; verified tails therefore remain
sampleable. Persisted scalar
channel arrays are intentionally excluded from `WorldModelBatch`; trusted
fixture setup may read them and issue the canonical capabilities passed to the
learner.

## Placement and verification

CUDA devices are enumerated with `torch.cuda.get_device_name`; construction
selects the first name containing `RTX 4090` and returns an explicit indexed
device. No code assumes a CUDA or PCI ordinal. The acceptance test sources its
2.5 steps/s threshold from `configs/acceptance.yaml`, exercises a true batch
16 x sequence 64 optimizer step on the named 4090, and skips only if no such
named device is visible. All functional quality tests use self-generated
fixture shards and require no emulator, VLM service, or network access.

## Consequences

The audit decoder adds parameters but stays off the continuous hot path unless
an explicit pixel target is supplied. Registry mutation requires rebuilding
the model so optimizer and checkpoint structure cannot silently drift. The
actor and world model share a stable 5120-d latent and 18-d action ABI, while
model occupants remain replaceable through the validated seat.
