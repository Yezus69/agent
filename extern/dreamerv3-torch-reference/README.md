# DreamerV3 PyTorch RSSM reference snapshot

This directory is a deliberately minimal, non-runtime vendor snapshot used to
audit AUTODIDACT's RSSM port.

- Upstream: `https://github.com/NM512/dreamerv3-torch`
- Pinned revision: `6ef8646d807cd10ce0c88e10a7e943211e7fc44c`
- Retrieved: 2026-08-29
- License: MIT; the upstream license is reproduced in `LICENSE`.
- Source excerpt: `rssm_reference.py` retains the relevant categorical RSSM,
  straight-through distribution, LayerNorm GRU, symlog, and balanced/free-bit
  KL equations from upstream `networks.py` and `tools.py`. Imports and class
  names were made self-contained; environment, replay, actor, and pixel-model
  code was intentionally not vendored.

AUTODIDACT never imports this directory. The maintained port lives in
`src/autodidact/worldmodel/rssm.py`; architectural adaptations and the exact
mapping to this snapshot are recorded in `docs/adr/ADR-001-world-model.md`.
