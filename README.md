# Couch

Build one agent that learns from pixels, controls and a manual. SM64 is the current test.
From a blank save, can the player discover a skill, correct a mistake and reuse the skill to earn
a first star? Each later objective tests how much the player retained and how quickly it learns.

The same learning problem arises in an unfamiliar kitchen. A robot asked for French omelettes
must discover the available ingredients and equipment, test its assumptions and recover when
something goes wrong. The game lets us investigate parts of that problem cheaply.

## Start here

1. Read the [charter](AGENTS.md) for the evidence rules, allowed priors and limits on assistance.
2. Check [failed approaches](docs/FAILED.md) and [recorded results](lab/results.jsonl) before investing compute.
3. Review the [independent player](docs/INDEPENDENT_LEARNING.md) and [paired blank-save trials](docs/BLANK_SKILLS.md).
   Inspect actual play alongside the reported measurements.
4. See [research teams](docs/RESEARCH_TEAMS.md) for the current organization. The [research history](docs/STATE.md)
   includes retired architectures and earlier protocols.
5. The [research director](docs/RESEARCH_DIRECTOR.md) can select, fund, run and audit successive investigations
   from a standing goal and a finite allocation.

## Earlier experiments

The retired Lumine and NitroGen player, earlier teacher scripts and six-hour review scheduler
are preserved at commit `6e926fe7`. The workstation also has a [verified source snapshot](runs/lab/source-archive/6e926fe7/).
Historical reports describe the code used at the time. See [campaign operations](docs/RESEARCH_TEAMS.md#operations)
for the current process.

## Tests

```bash
~/venvs/gpu/bin/python -m pytest -q
```
