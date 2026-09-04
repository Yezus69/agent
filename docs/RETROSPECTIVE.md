# Retired architectures: `mind` and AUTODIDACT

**Status (2026-09-02).** The retired `scripts/core/` and `src/autodidact/`
implementations and their dedicated CI, tests, configs, ADRs, and reference
snapshot were removed. The obsolete root README was removed too. The active v4
agent in `src/agent/`, game interface in `src/sm64rl/`, boot action record, and
custom SM64 source in `extern/sm64-port/` remain. The old boot certificate was
removed because it named a superseded executable; the retained action record
was smoke-tested against the current native build. `docs/ARCHITECTURE.md` is
the current design and source of truth.

This note preserves what the deleted systems attempted, what their compute
established, and why they were retired. Neither system used human gameplay
demonstrations as policy-training data.

## Legacy `mind`

### What it was

`scripts/core/mind/` was a monolithic game-playing learner. It combined an RSSM
world model, imagination actor-critic learning, replay, self-imitation, place
memory, novelty-driven exploration, savestate curricula, and optional VLM
guidance. One policy was expected to discover and learn long sequences spanning
menus, navigation, level entry, traversal, and objectives.

### What the compute achieved

- The main live-SM64 lineage consumed about **5.23 million decisions** and
  **211,000 learner steps**, discovered about **55,000 archive nodes** across
  five scenes, and recorded 189 deaths.
- Exploration entered the castle and Bob-omb Battlefield without an expert
  route or human demonstration.
- It earned **zero stars**. The strongest located sealed student-only result
  entered a second scene in **1 of 16** episodes; a later evaluation was 0 of
  16.

### Why it failed

- Credit assignment still crossed minute-long action chains. Rare discoveries
  did not become reliable closed-loop skills.
- Novelty was easier to optimize than progress. The learner repeatedly exploited
  door oscillation, moat swimming, and water novelty.
- Much of the real intelligence remained in the human debugging loop: inspect
  footage, change shaping or archive selection, and restart training.
- Slow VLM suggestions and scripted navigation were unsuitable for real-time
  motor control and did not solve policy learning.

## AUTODIDACT (v3)

### What it was

`src/autodidact/` was a much larger attempt to make the entire research loop
safe and autonomous. It combined native environment workers, DINO/RSSM
perception, policy and learner services, goals, archives, reward capabilities,
ledgers, audits, safety gates, recovery logic, and orchestration.

### What the compute achieved

- Its infrastructure reached a 12-instance native soak and a suite of **694
  passing tests**.
- A representative five-hour run processed about **684,000 observations** at
  roughly **38 observations per second**.
- In those five hours the learner completed only **93 gradient updates**, kept
  effectively random action entropy, and recorded 34 alarms.
- It demonstrated infrastructure operation, not learned live-game competence;
  no successful learned SM64 behavior was established.

### Why it failed

- Infrastructure dominated the experiment: roughly 32,000 lines of
  orchestration and 37,000 lines of tests surrounded about 10,000 lines of
  learning code. Nine soak attempts failed on ledger, locking, admission, or
  recovery defects.
- A large RSSM/DINO inference path and 12 emulators contending for one GPU
  produced about **350 ms p99 latency**, starving the learner of useful updates.
- Cryptographic reward capabilities, hashing, ledgers, audits, and sandboxed
  checkers made measurement and iteration costly without improving behavior.
- Scripted menu pilots and seed players asked a multi-second-latency VLM to do
  motor control, which was the wrong timescale and the wrong role.

## Lasting result

These systems produced useful negative evidence: archive coverage is not the
same as learned competence; intrinsic novelty does not reliably represent game
progress; rare success must be converted into short-horizon, repeatable skills;
and research infrastructure must justify its cost in measured behavior. Their
removal is not evidence that the current v4 design is solved. It means only that future
work should not carry these two failed implementations forward.
